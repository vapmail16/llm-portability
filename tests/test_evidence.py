import json

from helpers import run_with
from llmport.compare import compare
from llmport.dashboard import build_dashboard
from llmport.evidence import EvidenceReport, build_evidence
from llmport.gate import GateConfig, evaluate_gate

GATE = GateConfig(task="t", must_not_regress={"field_accuracy": 0.0})


def _report(wrong=frozenset()):
    base, cand = run_with(), run_with(set(wrong), profile_id="t@cand<x>@v1")
    comparison = compare(base, cand)
    history = [
        {
            "iteration": 0,
            "strategy": "none",
            "profile_id": cand.profile_id,
            "changes": "as given",
            "gate_outcome": "PASS",
            "field_accuracy": 1.0,
        }
    ]
    return build_evidence(comparison, evaluate_gate(comparison, GATE), base, cand, history)


def test_build_and_save_all_formats(tmp_path):
    report = _report({2, 4, 6, 8, 10, 12})
    assert report.outcome == "FAIL"
    assert report.baseline["profile_id"] == "t@fake@v1"
    paths = report.save(tmp_path)
    md = paths["md"].read_text()
    assert "**Gate outcome: FAIL**" in md
    assert "| FAIL | no regression: field_accuracy | overall |" in md
    assert "amount: wrong value" in md
    assert "regressed" in md
    html = paths["html"].read_text()
    assert "t@cand&lt;x&gt;@v1" in html and "<x>" not in html  # escaped
    assert json.loads(paths["json"].read_text())["report_id"] == report.report_id


def test_round_trip(tmp_path):
    report = _report()
    loaded = EvidenceReport.load(report.save(tmp_path)["json"])
    assert loaded == EvidenceReport(**json.loads(json.dumps(report.to_dict(), default=str)))
    assert loaded.outcome == "PASS"


def test_report_id_changes_with_content():
    assert _report().report_id != _report({1}).report_id


def test_dashboard_lists_reports(tmp_path):
    _report().save(tmp_path)
    _report({3}).save(tmp_path)
    html = build_dashboard(tmp_path).read_text()
    assert html.count("<tr>") == 3  # header + 2 reports
    assert "PASS" in html and "open</a>" in html
