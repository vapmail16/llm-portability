"""The evidence report: the record that makes a model switch defensible.

Saved as JSON (machine-readable, hashed, what the registry checks) plus Markdown and HTML for
reviewers.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from importlib.resources import files
from pathlib import Path
from typing import Any

from jinja2 import Environment, StrictUndefined

from llmport.compare import METRIC_LABELS, Comparison
from llmport.gate import GateDecision
from llmport.runner import EvalRun


@dataclass
class EvidenceReport:
    report_id: str
    created_at: str
    task: str
    gt_version: str
    split: str | None
    baseline: dict[str, Any]
    candidate: dict[str, Any]
    comparison: dict[str, Any]
    gate: dict[str, Any]
    adaptation_history: list[dict[str, Any]] = field(default_factory=list)
    approval: dict[str, Any] | None = None

    @property
    def outcome(self) -> str:
        return self.gate["outcome"]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save(self, directory: str | Path) -> dict[str, Path]:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        paths = {
            "json": directory / f"{self.report_id}.json",
            "md": directory / f"{self.report_id}.md",
            "html": directory / f"{self.report_id}.html",
        }
        paths["json"].write_text(json.dumps(self.to_dict(), indent=2, default=str), "utf-8")
        paths["md"].write_text(render_report(self, "evidence.md.j2"), "utf-8")
        paths["html"].write_text(render_report(self, "evidence.html.j2"), "utf-8")
        return paths

    @classmethod
    def load(cls, path: str | Path) -> EvidenceReport:
        return cls(**json.loads(Path(path).read_text(encoding="utf-8")))


def _slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", text)


def _side(run: EvalRun) -> dict[str, Any]:
    return {
        "profile_id": run.profile_id,
        "model": run.model,
        "run_id": run.run_id,
        "attempts": run.metrics.attempts,
    }


def build_evidence(
    comparison: Comparison,
    decision: GateDecision,
    baseline_run: EvalRun,
    candidate_run: EvalRun,
    adaptation_history: list[dict[str, Any]] | None = None,
) -> EvidenceReport:
    created_at = datetime.now(UTC).isoformat(timespec="seconds")
    comparison_dict, gate_dict = comparison.to_dict(), decision.to_dict()
    digest = hashlib.sha256(
        json.dumps({"c": comparison_dict, "g": gate_dict}, sort_keys=True, default=str).encode()
    ).hexdigest()[:8]
    return EvidenceReport(
        report_id=f"{created_at[:10]}-{_slug(candidate_run.profile_id)}-{digest}",
        created_at=created_at,
        task=comparison.task,
        gt_version=comparison.gt_version,
        split=comparison.split,
        baseline=_side(baseline_run),
        candidate=_side(candidate_run),
        comparison=comparison_dict,
        gate=gate_dict,
        adaptation_history=adaptation_history or [],
    )


# ---- rendering -------------------------------------------------------------------------


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value * 100:.1f}%"


def _pp(value: float | None) -> str:
    return "n/a" if value is None else f"{value * 100:+.1f}"


def _ci(metric: dict[str, Any]) -> str:
    lo, hi = metric.get("ci_low"), metric.get("ci_high")
    return "n/a" if lo is None or hi is None else f"[{lo * 100:+.1f}, {hi * 100:+.1f}]"


def _pval(value: float | None) -> str:
    return "—" if value is None else f"{value:.3f}"


def _num(value: float | None, digits: int = 0) -> str:
    return "n/a" if value is None else f"{value:,.{digits}f}"


def render_report(report: EvidenceReport, template: str) -> str:
    env = Environment(
        undefined=StrictUndefined,
        autoescape=template.endswith(".html.j2"),
        trim_blocks=True,
        lstrip_blocks=True,
        keep_trailing_newline=True,
    )
    env.filters.update(pct=_pct, pp=_pp, pval=_pval, num=_num)
    env.globals.update(ci=_ci, labels=METRIC_LABELS)
    source = files("llmport").joinpath("templates", template).read_text(encoding="utf-8")
    return env.from_string(source).render(r=report.to_dict(), c=report.comparison)
