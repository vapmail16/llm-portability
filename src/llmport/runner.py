"""Run one task profile over a ground-truth set and measure it."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from llmport.adapters import AdapterError, ModelAdapter, build_adapter, generation_params
from llmport.ground_truth import Case, GroundTruth
from llmport.normaliser import generate_validated
from llmport.profiles import Profile, build_messages
from llmport.scorers import CaseScore, FieldResult, score_case
from llmport.tasks import Task


@dataclass
class AttemptResult:
    case_id: str
    attempt: int
    slices: list[str]
    output: Any
    raw_text: str | None
    schema_valid: bool
    schema_errors: list[str]
    score: CaseScore
    error: str | None
    model_calls: int
    latency_ms: float
    input_tokens: int
    output_tokens: int


@dataclass
class Metrics:
    attempts: int
    schema_validity: float
    field_accuracy: float
    critical_field_recall: float | None  # None when no critical fields were scored
    exact_match_rate: float
    hallucination_rate: float | None  # share of "not stated" fields the model filled in
    error_rate: float
    latency_p50_ms: float | None
    latency_p95_ms: float | None
    input_tokens: int
    output_tokens: int


@dataclass
class EvalRun:
    run_id: str
    task: str
    profile_id: str
    model: str
    gt_version: str
    split: str | None
    repeats: int
    started_at: str
    finished_at: str
    metrics: Metrics
    slice_metrics: dict[str, Metrics]
    results: list[AttemptResult] = field(repr=False)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save(self, directory: str | Path) -> Path:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{self.run_id}.json"
        path.write_text(json.dumps(self.to_dict(), indent=2, default=str), encoding="utf-8")
        return path


def _ratio(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def _percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return ordered[max(0, math.ceil(pct / 100 * len(ordered)) - 1)]


def compute_metrics(results: list[AttemptResult]) -> Metrics:
    if not results:
        raise ValueError("no results to measure")
    n = len(results)
    scores = [r.score for r in results]
    latencies = [r.latency_ms for r in results if r.error is None]
    return Metrics(
        attempts=n,
        schema_validity=sum(r.schema_valid for r in results) / n,
        field_accuracy=sum(s.correct_count for s in scores) / max(1, sum(s.total for s in scores)),
        critical_field_recall=_ratio(
            sum(s.critical_correct for s in scores), sum(s.critical_total for s in scores)
        ),
        exact_match_rate=sum(s.exact_match for s in scores) / n,
        hallucination_rate=_ratio(
            sum(s.hallucinated_count for s in scores), sum(s.null_expected_count for s in scores)
        ),
        error_rate=sum(r.error is not None for r in results) / n,
        latency_p50_ms=_percentile(latencies, 50),
        latency_p95_ms=_percentile(latencies, 95),
        input_tokens=sum(r.input_tokens for r in results),
        output_tokens=sum(r.output_tokens for r in results),
    )


def _run_one(
    task: Task,
    profile: Profile,
    adapter: ModelAdapter,
    params: dict[str, Any],
    case: Case,
    attempt: int,
    max_repairs: int,
) -> AttemptResult:
    messages = build_messages(task, profile, case.input)  # template errors abort the run
    try:
        norm = generate_validated(
            adapter,
            messages,
            schema=task.schema,
            params=params,
            use_native_schema=profile.output_strategy == "json_schema",
            tools=task.neutral_tools(),
            max_repairs=max_repairs,
        )
    except AdapterError as exc:
        return AttemptResult(
            case_id=case.case_id,
            attempt=attempt,
            slices=case.slices,
            output=None,
            raw_text=None,
            schema_valid=False,
            schema_errors=[],
            score=score_case(
                case.expected,
                None,
                schema_valid=False,
                critical_fields=task.critical_fields,
                unordered_fields=task.unordered_fields,
            ),
            error=str(exc),
            model_calls=0,
            latency_ms=0.0,
            input_tokens=0,
            output_tokens=0,
        )
    return AttemptResult(
        case_id=case.case_id,
        attempt=attempt,
        slices=case.slices,
        output=norm.output,
        raw_text=norm.responses[-1].text,
        schema_valid=norm.valid,
        schema_errors=norm.errors,
        score=score_case(
            case.expected,
            norm.output,
            schema_valid=norm.valid,
            critical_fields=task.critical_fields,
            unordered_fields=task.unordered_fields,
        ),
        error=None,
        model_calls=norm.attempts,
        latency_ms=sum(r.latency_ms for r in norm.responses),
        input_tokens=sum(r.input_tokens or 0 for r in norm.responses),
        output_tokens=sum(r.output_tokens or 0 for r in norm.responses),
    )


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def run_eval(
    task: Task,
    profile: Profile,
    ground_truth: GroundTruth,
    adapter: ModelAdapter | None = None,
    *,
    repeats: int = 1,
    max_workers: int = 4,
    max_repairs: int = 1,
    on_result: Callable[[AttemptResult], None] | None = None,
) -> EvalRun:
    if not (profile.task == task.name == ground_truth.task):
        raise ValueError(
            f"task mismatch: task={task.name!r}, profile.task={profile.task!r}, "
            f"ground_truth.task={ground_truth.task!r}"
        )
    if repeats < 1:
        raise ValueError("repeats must be >= 1")
    adapter = adapter or build_adapter(profile)
    params = generation_params(profile)
    jobs = [(case, i) for case in ground_truth.cases for i in range(repeats)]

    started_at = _now()
    with ThreadPoolExecutor(max_workers=max(1, max_workers)) as pool:
        futures = [
            pool.submit(_run_one, task, profile, adapter, params, case, i, max_repairs)
            for case, i in jobs
        ]
        results = []
        for future in futures:
            result = future.result()
            results.append(result)
            if on_result:
                on_result(result)
    finished_at = _now()

    slice_names = sorted({s for r in results for s in r.slices})
    slice_metrics = {
        name: compute_metrics([r for r in results if name in r.slices]) for name in slice_names
    }

    digest = hashlib.sha256(
        json.dumps(
            {
                "profile": profile.model_dump(),
                "gt_version": ground_truth.version,
                "split": ground_truth.split,
                "outputs": [(r.case_id, r.attempt, r.raw_text, r.error) for r in results],
            },
            sort_keys=True,
            default=str,
        ).encode()
    ).hexdigest()[:8]
    stamp = started_at.replace(":", "").replace("-", "").replace("+0000", "Z")
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", profile.profile_id)

    return EvalRun(
        run_id=f"{stamp}-{slug}-{digest}",
        task=task.name,
        profile_id=profile.profile_id,
        model=profile.model.litellm_name,
        gt_version=ground_truth.version,
        split=ground_truth.split,
        repeats=repeats,
        started_at=started_at,
        finished_at=finished_at,
        metrics=compute_metrics(results),
        slice_metrics=slice_metrics,
        results=results,
    )


def load_run(path: str | Path) -> EvalRun:
    """Read a saved run record back into an EvalRun."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    results = []
    for r in data["results"]:
        score = CaseScore(
            schema_valid=r["score"]["schema_valid"],
            fields=[FieldResult(**f) for f in r["score"]["fields"]],
        )
        results.append(AttemptResult(**{**r, "score": score}))
    return EvalRun(
        **{
            **data,
            "metrics": Metrics(**data["metrics"]),
            "slice_metrics": {k: Metrics(**v) for k, v in data["slice_metrics"].items()},
            "results": results,
        }
    )
