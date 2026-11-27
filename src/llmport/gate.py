"""The acceptance gate: business-owned criteria a candidate must meet before it may replace
the current model.

A regression check fails only when the candidate is worse beyond the tolerance with 95%
confidence; a point estimate beyond tolerance that is not statistically clear is a warning
(needs a human sign-off). Absolute bounds and operational limits are hard checks.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, model_validator

from llmport.compare import QUALITY_METRICS, Comparison, GroupComparison

Outcome = Literal["PASS", "PASS_WITH_WARNINGS", "FAIL"]
Status = Literal["ok", "warn", "fail"]
_EPS = 1e-12


class Bound(BaseModel):
    min: float | None = None
    max: float | None = None


class GateConfig(BaseModel):
    task: str
    # metric -> tolerated worsening, in percentage points (0 = must not be worse at all)
    must_not_regress: dict[str, float] = Field(default_factory=dict)
    # metric -> absolute bound on the candidate, as a fraction (0.95 = 95%)
    absolute: dict[str, Bound] = Field(default_factory=dict)
    per_slice: bool = True  # apply must_not_regress to every slice as well as overall
    min_slice_attempts: int = 5  # smaller slices are too noisy to gate on
    max_latency_p95_ms: float | None = None
    max_tokens_ratio: float | None = None  # candidate tokens per attempt / baseline

    @model_validator(mode="after")
    def _known_metrics(self) -> GateConfig:
        unknown = sorted((set(self.must_not_regress) | set(self.absolute)) - set(QUALITY_METRICS))
        if unknown:
            raise ValueError(f"unknown metrics {unknown}; use {sorted(QUALITY_METRICS)}")
        return self


def load_gate(path: str | Path) -> GateConfig:
    return GateConfig.model_validate(yaml.safe_load(Path(path).read_text(encoding="utf-8")))


@dataclass
class Check:
    name: str
    scope: str
    status: Status
    detail: str


@dataclass
class GateDecision:
    outcome: Outcome
    checks: list[Check]
    criteria: dict[str, Any]

    @property
    def failures(self) -> list[Check]:
        return [c for c in self.checks if c.status == "fail"]

    @property
    def warnings(self) -> list[Check]:
        return [c for c in self.checks if c.status == "warn"]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _pp(fraction: float) -> str:
    return f"{fraction * 100:.2f} pp"


def _regression_check(metric: str, tolerance_pp: float, group: GroupComparison) -> Check | None:
    d = group.metrics[metric]
    worse, worse_low = d.worse_by, d.worse_by_lower_bound
    if worse is None or worse_low is None:
        return None  # not measurable in this group (e.g. no critical fields)
    tolerance = tolerance_pp / 100
    name = f"no regression: {metric}"
    if worse_low > tolerance + _EPS:
        return Check(
            name,
            group.name,
            "fail",
            f"worse by {_pp(worse)} (at least {_pp(worse_low)} with 95% confidence); "
            f"tolerance {tolerance_pp} pp",
        )
    if worse > tolerance + _EPS:
        return Check(
            name,
            group.name,
            "warn",
            f"worse by {_pp(worse)}, beyond the {tolerance_pp} pp tolerance but not "
            f"statistically clear on {group.n_cases} cases",
        )
    return Check(name, group.name, "ok", f"change {_pp(-worse)} (tolerance {tolerance_pp} pp)")


def evaluate_gate(comparison: Comparison, config: GateConfig) -> GateDecision:
    if config.task != comparison.task:
        raise ValueError(f"gate is for task {config.task!r}, comparison is {comparison.task!r}")
    groups = [comparison.overall]
    if config.per_slice:
        groups += [
            g
            for g in comparison.slices.values()
            if g.candidate_attempts >= config.min_slice_attempts
        ]

    checks: list[Check] = []
    for metric, tolerance_pp in config.must_not_regress.items():
        for group in groups:
            check = _regression_check(metric, tolerance_pp, group)
            if check:
                checks.append(check)

    for metric, bound in config.absolute.items():
        value = comparison.overall.metrics[metric].candidate
        name = f"bound: {metric}"
        if value is None:
            checks.append(Check(name, "overall", "warn", "not measured on this ground truth"))
        elif bound.min is not None and value < bound.min - _EPS:
            checks.append(Check(name, "overall", "fail", f"{value:.2%} < minimum {bound.min:.2%}"))
        elif bound.max is not None and value > bound.max + _EPS:
            checks.append(Check(name, "overall", "fail", f"{value:.2%} > maximum {bound.max:.2%}"))
        else:
            checks.append(Check(name, "overall", "ok", f"{value:.2%} within bounds"))

    ops = comparison.operational
    if config.max_latency_p95_ms is not None and ops.candidate_latency_p95_ms is not None:
        latency = ops.candidate_latency_p95_ms
        ok = latency <= config.max_latency_p95_ms
        checks.append(
            Check(
                "latency p95",
                "overall",
                "ok" if ok else "fail",
                f"{latency:.0f} ms (max {config.max_latency_p95_ms:.0f} ms)",
            )
        )
    if config.max_tokens_ratio is not None and ops.tokens_ratio is not None:
        ok = ops.tokens_ratio <= config.max_tokens_ratio
        checks.append(
            Check(
                "token usage vs baseline",
                "overall",
                "ok" if ok else "fail",
                f"{ops.tokens_ratio:.2f}x (max {config.max_tokens_ratio:.2f}x)",
            )
        )

    if any(c.status == "fail" for c in checks):
        outcome: Outcome = "FAIL"
    elif any(c.status == "warn" for c in checks):
        outcome = "PASS_WITH_WARNINGS"
    else:
        outcome = "PASS"
    return GateDecision(outcome=outcome, checks=checks, criteria=config.model_dump())
