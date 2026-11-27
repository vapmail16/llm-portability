"""Compare a candidate eval run with a baseline run on the same ground truth.

Paired by case: both runs saw the same cases, so deltas, confidence intervals (bootstrap over
cases) and significance tests (exact McNemar for pass/fail metrics) use that pairing. Small
noise is therefore not reported as a regression.
"""

from __future__ import annotations

import math
import random
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from typing import Any

from llmport.runner import EvalRun

# metric -> higher is better?
QUALITY_METRICS: dict[str, bool] = {
    "schema_validity": True,
    "field_accuracy": True,
    "critical_field_recall": True,
    "exact_match_rate": True,
    "hallucination_rate": False,
    "error_rate": False,
}
METRIC_LABELS = {
    "schema_validity": "Schema validity",
    "field_accuracy": "Field accuracy",
    "critical_field_recall": "Critical-field recall",
    "exact_match_rate": "Exact match",
    "hallucination_rate": "Hallucination rate",
    "error_rate": "Error rate",
}
_PASS_FAIL_METRICS = {"schema_validity", "exact_match_rate", "error_rate"}


@dataclass
class _CaseAgg:
    slices: list[str]
    num: dict[str, int]
    den: dict[str, int]
    wrong_fields: list[str]

    def passed(self, metric: str) -> bool:
        return self.den[metric] > 0 and self.num[metric] / self.den[metric] >= 0.5


def _aggregate(run: EvalRun) -> dict[str, _CaseAgg]:
    """Per case, numerators/denominators of every metric, summed over repeats."""
    by_case = defaultdict(list)
    for r in run.results:
        by_case[r.case_id].append(r)
    aggs = {}
    for case_id, rs in by_case.items():
        n = len(rs)
        scores = [r.score for r in rs]
        aggs[case_id] = _CaseAgg(
            slices=rs[0].slices,
            num={
                "schema_validity": sum(r.schema_valid for r in rs),
                "field_accuracy": sum(s.correct_count for s in scores),
                "critical_field_recall": sum(s.critical_correct for s in scores),
                "exact_match_rate": sum(s.exact_match for s in scores),
                "hallucination_rate": sum(s.hallucinated_count for s in scores),
                "error_rate": sum(r.error is not None for r in rs),
            },
            den={
                "schema_validity": n,
                "field_accuracy": sum(s.total for s in scores),
                "critical_field_recall": sum(s.critical_total for s in scores),
                "exact_match_rate": n,
                "hallucination_rate": sum(s.null_expected_count for s in scores),
                "error_rate": n,
            },
            wrong_fields=sorted({f.field for s in scores for f in s.fields if not f.correct}),
        )
    return aggs


def _ratio(num: float, den: float) -> float | None:
    return num / den if den else None


@dataclass
class MetricDelta:
    metric: str
    higher_is_better: bool
    baseline: float | None
    candidate: float | None
    delta: float | None  # candidate - baseline
    ci_low: float | None  # 95% bootstrap interval of delta
    ci_high: float | None
    p_value: float | None  # exact McNemar, pass/fail metrics only

    @property
    def worse_by(self) -> float | None:
        """How much worse the candidate is (positive = worse), as a fraction."""
        if self.delta is None:
            return None
        return -self.delta if self.higher_is_better else self.delta

    @property
    def worse_by_lower_bound(self) -> float | None:
        """95%-confident lower bound on how much worse the candidate is."""
        if self.ci_low is None or self.ci_high is None:
            return self.worse_by
        return -self.ci_high if self.higher_is_better else self.ci_low


@dataclass
class GroupComparison:
    name: str
    n_cases: int
    baseline_attempts: int
    candidate_attempts: int
    metrics: dict[str, MetricDelta]


@dataclass
class Flip:
    case_id: str
    direction: str  # "regressed" | "improved"
    slices: list[str]
    baseline_wrong: list[str]
    candidate_wrong: list[str]


@dataclass
class FailureCluster:
    signature: str  # e.g. "maturity_date: wrong value"
    attempts: int
    case_ids: list[str]
    examples: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class Operational:
    baseline_latency_p95_ms: float | None
    candidate_latency_p95_ms: float | None
    baseline_tokens_per_attempt: float
    candidate_tokens_per_attempt: float
    tokens_ratio: float | None


@dataclass
class Comparison:
    task: str
    gt_version: str
    split: str | None
    baseline_run_id: str
    candidate_run_id: str
    baseline_profile_id: str
    candidate_profile_id: str
    bootstrap_samples: int
    overall: GroupComparison
    slices: dict[str, GroupComparison]
    flips: list[Flip]
    clusters: list[FailureCluster]
    operational: Operational

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _bootstrap_ci(
    base: list[_CaseAgg], cand: list[_CaseAgg], metric: str, samples: int, rng: random.Random
) -> tuple[float | None, float | None]:
    n = len(base)
    if n < 2 or samples <= 0:
        return None, None
    bn = [a.num[metric] for a in base]
    bd = [a.den[metric] for a in base]
    cn = [a.num[metric] for a in cand]
    cd = [a.den[metric] for a in cand]
    deltas = []
    for _ in range(samples):
        idx = [rng.randrange(n) for _ in range(n)]
        b = _ratio(sum(bn[i] for i in idx), sum(bd[i] for i in idx))
        c = _ratio(sum(cn[i] for i in idx), sum(cd[i] for i in idx))
        if b is not None and c is not None:
            deltas.append(c - b)
    if not deltas:
        return None, None
    deltas.sort()
    last = len(deltas) - 1
    return deltas[int(0.025 * last)], deltas[math.ceil(0.975 * last)]


def mcnemar_exact(regressed: int, improved: int) -> float:
    """Two-sided exact McNemar test on the discordant pairs."""
    n = regressed + improved
    if n == 0:
        return 1.0
    k = min(regressed, improved)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2**n)


def _compare_group(
    name: str,
    ids: list[str],
    base_aggs: dict[str, _CaseAgg],
    cand_aggs: dict[str, _CaseAgg],
    samples: int,
    seed: int,
) -> GroupComparison:
    base = [base_aggs[i] for i in ids]
    cand = [cand_aggs[i] for i in ids]
    metrics = {}
    for metric, higher_is_better in QUALITY_METRICS.items():
        b = _ratio(sum(a.num[metric] for a in base), sum(a.den[metric] for a in base))
        c = _ratio(sum(a.num[metric] for a in cand), sum(a.den[metric] for a in cand))
        delta = c - b if b is not None and c is not None else None
        lo, hi = (None, None)
        if delta is not None:
            rng = random.Random(f"{seed}:{name}:{metric}")
            lo, hi = _bootstrap_ci(base, cand, metric, samples, rng)
        p_value = None
        if metric in _PASS_FAIL_METRICS:
            # "good" per case: passed for higher-is-better metrics, not failed otherwise
            good_b = [a.passed(metric) == higher_is_better for a in base]
            good_c = [a.passed(metric) == higher_is_better for a in cand]
            pairs = list(zip(good_b, good_c, strict=True))
            regressed = sum(b_ok and not c_ok for b_ok, c_ok in pairs)
            improved = sum(c_ok and not b_ok for b_ok, c_ok in pairs)
            p_value = mcnemar_exact(regressed, improved)
        metrics[metric] = MetricDelta(metric, higher_is_better, b, c, delta, lo, hi, p_value)
    return GroupComparison(
        name=name,
        n_cases=len(ids),
        baseline_attempts=sum(a.den["schema_validity"] for a in base),
        candidate_attempts=sum(a.den["schema_validity"] for a in cand),
        metrics=metrics,
    )


def failure_clusters(run: EvalRun, max_examples: int = 3) -> list[FailureCluster]:
    """Group a run's failures by signature, most frequent first."""
    groups: dict[str, FailureCluster] = {}

    def add(signature: str, case_id: str, example: dict[str, Any] | None) -> None:
        cluster = groups.setdefault(signature, FailureCluster(signature, 0, []))
        cluster.attempts += 1
        if case_id not in cluster.case_ids:
            cluster.case_ids.append(case_id)
            if example is not None and len(cluster.examples) < max_examples:
                cluster.examples.append({"case_id": case_id, **example})

    for r in run.results:
        if r.error is not None:
            add("error: model call failed", r.case_id, {"error": r.error})
            continue
        for err in r.schema_errors:
            add(f"schema: {err.split(':', 1)[0]}", r.case_id, {"error": err})
        for f in r.score.fields:
            if f.correct:
                continue
            if f.hallucinated:
                kind = "invented value (expected not stated)"
            elif f.actual is None:
                kind = "missing"
            else:
                kind = "wrong value"
            add(f"{f.field}: {kind}", r.case_id, {"expected": f.expected, "actual": f.actual})
    return sorted(groups.values(), key=lambda c: (-c.attempts, c.signature))


def _tokens_per_attempt(run: EvalRun) -> float:
    m = run.metrics
    return (m.input_tokens + m.output_tokens) / m.attempts


def compare(
    baseline: EvalRun, candidate: EvalRun, *, bootstrap_samples: int = 1000, seed: int = 0
) -> Comparison:
    for attr in ("task", "gt_version", "split"):
        if getattr(baseline, attr) != getattr(candidate, attr):
            raise ValueError(
                f"runs differ in {attr}: {getattr(baseline, attr)!r} vs "
                f"{getattr(candidate, attr)!r}; compare runs on the same ground truth"
            )
    base_aggs, cand_aggs = _aggregate(baseline), _aggregate(candidate)
    if set(base_aggs) != set(cand_aggs):
        only = sorted(set(base_aggs) ^ set(cand_aggs))
        raise ValueError(f"runs cover different cases, e.g. {only[:5]}")
    ids = sorted(base_aggs)

    overall = _compare_group("overall", ids, base_aggs, cand_aggs, bootstrap_samples, seed)
    slice_names = sorted({s for a in base_aggs.values() for s in a.slices})
    slices = {
        s: _compare_group(
            s,
            [i for i in ids if s in base_aggs[i].slices],
            base_aggs,
            cand_aggs,
            bootstrap_samples,
            seed,
        )
        for s in slice_names
    }

    flips = []
    for i in ids:
        was, now = base_aggs[i].passed("exact_match_rate"), cand_aggs[i].passed("exact_match_rate")
        if was != now:
            flips.append(
                Flip(
                    case_id=i,
                    direction="regressed" if was else "improved",
                    slices=base_aggs[i].slices,
                    baseline_wrong=base_aggs[i].wrong_fields,
                    candidate_wrong=cand_aggs[i].wrong_fields,
                )
            )

    base_tpa, cand_tpa = _tokens_per_attempt(baseline), _tokens_per_attempt(candidate)
    return Comparison(
        task=baseline.task,
        gt_version=baseline.gt_version,
        split=baseline.split,
        baseline_run_id=baseline.run_id,
        candidate_run_id=candidate.run_id,
        baseline_profile_id=baseline.profile_id,
        candidate_profile_id=candidate.profile_id,
        bootstrap_samples=bootstrap_samples,
        overall=overall,
        slices=slices,
        flips=flips,
        clusters=failure_clusters(candidate),
        operational=Operational(
            baseline_latency_p95_ms=baseline.metrics.latency_p95_ms,
            candidate_latency_p95_ms=candidate.metrics.latency_p95_ms,
            baseline_tokens_per_attempt=base_tpa,
            candidate_tokens_per_attempt=cand_tpa,
            tokens_ratio=cand_tpa / base_tpa if base_tpa else None,
        ),
    )
