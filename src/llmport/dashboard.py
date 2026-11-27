"""A one-page index of every evidence report in a directory, newest first."""

from __future__ import annotations

from pathlib import Path

from jinja2 import Environment

from llmport.evidence import EvidenceReport

_TEMPLATE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Model migrations</title>
<style>
  :root { --fg:#1d2330; --muted:#5d6676; --line:#dfe3ea; --bg:#fff; --ok:#1e7d45; --warn:#9a6200; --fail:#b42318; }
  @media (prefers-color-scheme: dark) { :root { --fg:#e6e9ef; --muted:#9aa3b2; --line:#333a46; --bg:#14171c; --ok:#5fd394; --warn:#f0b54a; --fail:#ff7a6e; } }
  body { font: 15px/1.5 system-ui, -apple-system, Segoe UI, sans-serif; color: var(--fg); background: var(--bg); max-width: 1200px; margin: 2rem auto; padding: 0 1.25rem; }
  table { border-collapse: collapse; width: 100%; font-size: .9rem; }
  th, td { text-align: left; padding: .4rem .6rem; border-bottom: 1px solid var(--line); }
  th { color: var(--muted); } td.n { text-align: right; font-variant-numeric: tabular-nums; }
  .PASS { color: var(--ok); } .PASS_WITH_WARNINGS { color: var(--warn); } .FAIL { color: var(--fail); }
  a { color: inherit; } code { font-size: .85em; }
</style></head><body>
<h1>Model migrations</h1>
<p style="color:var(--muted)">{{ reports | length }} evidence report(s).</p>
<table>
<tr><th>Created</th><th>Task</th><th>Baseline → candidate</th><th>Outcome</th><th class="n">Field accuracy Δ pp</th><th>Approval</th><th>Report</th></tr>
{% for r in reports %}
<tr>
  <td>{{ r.created_at }}</td><td>{{ r.task }}</td>
  <td><code>{{ r.baseline.model }}</code> → <code>{{ r.candidate.model }}</code></td>
  <td class="{{ r.outcome }}"><strong>{{ r.outcome | replace("_", " ") }}</strong></td>
  <td class="n">{{ delta(r) }}</td>
  <td>{{ r.approval.approved_by if r.approval else "—" }}</td>
  <td><a href="{{ r.report_id }}.html">open</a></td>
</tr>
{% endfor %}
</table></body></html>
"""


def _delta(report: EvidenceReport) -> str:
    value = report.comparison["overall"]["metrics"]["field_accuracy"]["delta"]
    return "n/a" if value is None else f"{value * 100:+.1f}"


def build_dashboard(reports_dir: str | Path, out: str | Path | None = None) -> Path:
    reports_dir = Path(reports_dir)
    reports = sorted(
        (EvidenceReport.load(p) for p in reports_dir.glob("*.json")),
        key=lambda r: r.created_at,
        reverse=True,
    )
    env = Environment(autoescape=True, trim_blocks=True, lstrip_blocks=True)
    html = env.from_string(_TEMPLATE).render(reports=reports, delta=_delta)
    out_path = Path(out) if out else reports_dir / "index.html"
    out_path.write_text(html, encoding="utf-8")
    return out_path
