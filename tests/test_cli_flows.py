"""The documented command-line flows, end to end, offline."""

import json
from pathlib import Path

from typer.testing import CliRunner

from llmport.cli import app

EXAMPLE = Path(__file__).parents[1] / "examples" / "loan_terms"
CAND = "extract_loan_terms@fake-fewshot@v1+a3"
BASE = "extract_loan_terms@fake-careful@v1"


def _ok(*args):
    result = CliRunner().invoke(app, [str(a) for a in args])
    assert result.exit_code == 0, result.output
    return result.output


def test_migrate_then_approve_canary_promote_rollback(tmp_path):
    out = _ok(
        "migrate",
        "--task",
        EXAMPLE / "task.yaml",
        "--baseline",
        EXAMPLE / "profiles" / "fake_careful.yaml",
        "--target",
        EXAMPLE / "profiles" / "fake_fewshot.yaml",
        "--ground-truth",
        EXAMPLE / "ground_truth.jsonl",
        "--gate",
        EXAMPLE / "gate.yaml",
        "--out",
        tmp_path / "mig",
    )
    assert "Gate outcome: PASS" in out
    profile = next((tmp_path / "mig" / "profiles").glob("*.yaml"))
    evidence = next((tmp_path / "mig" / "reports").glob("*.json"))
    reg = ["--registry", tmp_path / "registry"]

    _ok("registry", "register", "--profile", EXAMPLE / "profiles" / "fake_careful.yaml", *reg)
    _ok("registry", "approve", BASE, "--by", "Owner", "--initial", "--note", "in production", *reg)
    _ok("registry", "promote", "extract_loan_terms", BASE, *reg)
    _ok("registry", "register", "--profile", profile, "--evidence", evidence, *reg)

    refused = CliRunner().invoke(
        app, ["registry", "promote", "extract_loan_terms", CAND, *map(str, reg)]
    )
    assert refused.exit_code == 1 and "not approved" in refused.output

    _ok("registry", "approve", CAND, "--by", "Model Risk", *reg)
    _ok("registry", "canary", "extract_loan_terms", CAND, "--pct", "100", *reg)
    doc = json.loads((EXAMPLE / "ground_truth.jsonl").read_text().splitlines()[1])
    run_args = ["run", "--task", EXAMPLE / "task.yaml", "--input", json.dumps(doc["input"]), *reg]
    out = _ok(*run_args)
    assert "[canary]" in out and CAND in out
    assert json.loads(out[: out.rindex("}") + 1]) == doc["expected"]

    _ok("registry", "promote", "extract_loan_terms", CAND, *reg)
    assert f"active:   {CAND}" in _ok("registry", "status", *reg)
    assert BASE in _ok("registry", "rollback", "extract_loan_terms", *reg)
    assert BASE in _ok(*run_args)


def test_gate_command_on_saved_runs(tmp_path):
    common = [
        "--task",
        EXAMPLE / "task.yaml",
        "--ground-truth",
        EXAMPLE / "ground_truth.jsonl",
        "--split",
        "holdout",
        "--out",
        tmp_path / "runs",
    ]
    _ok("eval", "--profile", EXAMPLE / "profiles" / "fake_careful.yaml", *common)
    _ok("eval", "--profile", EXAMPLE / "profiles" / "fake.yaml", *common)
    runs = {p.name: p for p in (tmp_path / "runs").glob("*.json")}
    base = next(p for n, p in runs.items() if "careful" in n)
    cand = next(p for n, p in runs.items() if "regex" in n)
    out = _ok(
        "gate",
        "--baseline-run",
        base,
        "--candidate-run",
        cand,
        "--gate",
        EXAMPLE / "gate.yaml",
        "--out",
        tmp_path / "reports",
    )
    assert "Gate outcome: FAIL" in out and "template:letter" in out
    assert "Dashboard:" in _ok("dashboard", "--reports", tmp_path / "reports")
