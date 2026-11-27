"""Plain-text report of an eval run: metrics overall and per slice."""

from __future__ import annotations

from llmport.runner import EvalRun, Metrics

_ROWS: list[tuple[str, str, str]] = [
    ("attempts", "Attempts", "int"),
    ("schema_validity", "Schema validity", "pct"),
    ("field_accuracy", "Field accuracy", "pct"),
    ("critical_field_recall", "Critical-field recall", "pct"),
    ("exact_match_rate", "Exact match", "pct"),
    ("hallucination_rate", "Hallucination rate", "pct"),
    ("error_rate", "Error rate", "pct"),
    ("latency_p50_ms", "Latency p50 (ms)", "ms"),
    ("latency_p95_ms", "Latency p95 (ms)", "ms"),
]


def _fmt(value: float | int | None, kind: str) -> str:
    if value is None:
        return "n/a"
    if kind == "pct":
        return f"{value * 100:.1f}%"
    if kind == "ms":
        return f"{value:.0f}"
    return str(value)


def format_report(run: EvalRun) -> str:
    columns: list[tuple[str, Metrics]] = [("overall", run.metrics), *run.slice_metrics.items()]
    table = [["Metric", *(name for name, _ in columns)]]
    for attr, label, kind in _ROWS:
        table.append([label, *(_fmt(getattr(m, attr), kind) for _, m in columns)])
    widths = [max(len(row[i]) for row in table) for i in range(len(table[0]))]
    lines = [
        f"Task: {run.task}   Profile: {run.profile_id}   Model: {run.model}",
        f"Ground truth: {run.gt_version}   Repeats: {run.repeats}   Run: {run.run_id}",
        "",
    ]
    for i, row in enumerate(table):
        cells = [
            row[0].ljust(widths[0]),
            *(c.rjust(w) for c, w in zip(row[1:], widths[1:], strict=True)),
        ]
        lines.append("  ".join(cells))
        if i == 0:
            lines.append("  ".join("-" * w for w in widths))
    return "\n".join(lines)
