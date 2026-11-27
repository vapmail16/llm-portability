import pytest

from helpers import make_gt, run_with
from llmport.compare import compare
from llmport.gate import GateConfig, evaluate_gate, load_gate

STRICT = GateConfig(
    task="t",
    must_not_regress={"field_accuracy": 0.0, "critical_field_recall": 0.0},
    min_slice_attempts=5,
)


def test_identical_runs_pass():
    decision = evaluate_gate(compare(run_with(), run_with()), STRICT)
    assert decision.outcome == "PASS"
    assert {c.scope for c in decision.checks} == {"overall", "kind:even", "kind:odd"}


def test_clear_regression_fails_overall_and_in_the_slice():
    decision = evaluate_gate(compare(run_with(), run_with(set(range(0, 20, 2)))), STRICT)
    assert decision.outcome == "FAIL"
    failed = {(c.name, c.scope) for c in decision.failures}
    assert ("no regression: critical_field_recall", "kind:even") in failed
    assert ("no regression: critical_field_recall", "overall") in failed
    assert not any(c.scope == "kind:odd" for c in decision.failures)


def test_small_unclear_regression_is_a_warning():
    decision = evaluate_gate(compare(run_with(), run_with({7})), STRICT)
    assert decision.outcome == "PASS_WITH_WARNINGS"
    assert "not statistically clear" in decision.warnings[0].detail


def test_tolerance_absorbs_small_changes():
    lenient = STRICT.model_copy(
        update={"must_not_regress": {"field_accuracy": 5.0}, "per_slice": False}
    )
    assert evaluate_gate(compare(run_with(), run_with({7})), lenient).outcome == "PASS"


def test_absolute_bounds_and_operational_limits():
    config = GateConfig(
        task="t",
        absolute={"exact_match_rate": {"min": 0.99}, "hallucination_rate": {"max": 0.1}},
        max_tokens_ratio=1.2,
        max_latency_p95_ms=60_000,
    )
    decision = evaluate_gate(compare(run_with(tokens=10), run_with({1}, tokens=20)), config)
    by_name = {c.name: c for c in decision.checks}
    assert by_name["bound: exact_match_rate"].status == "fail"
    assert by_name["bound: hallucination_rate"].status == "warn"  # no "not stated" fields
    assert by_name["token usage vs baseline"].status == "fail"
    assert by_name["latency p95"].status == "ok"
    assert decision.outcome == "FAIL"


def test_small_slices_are_not_gated():
    config = STRICT.model_copy(update={"min_slice_attempts": 50})
    decision = evaluate_gate(compare(run_with(), run_with()), config)
    assert {c.scope for c in decision.checks} == {"overall"}


def test_config_validation(tmp_path):
    with pytest.raises(ValueError, match="unknown metrics"):
        GateConfig(task="t", must_not_regress={"accuracy": 1})
    with pytest.raises(ValueError, match="gate is for task"):
        evaluate_gate(compare(run_with(), run_with()), GateConfig(task="other"))
    (tmp_path / "g.yaml").write_text("task: t\nmust_not_regress: {field_accuracy: 0.5}\n")
    assert load_gate(tmp_path / "g.yaml").must_not_regress == {"field_accuracy": 0.5}


def test_split_runs_gate_on_their_own_cases():
    gt = make_gt()
    c = compare(run_with(gt=gt.subset("holdout")), run_with(gt=gt.subset("holdout")))
    assert c.split == "holdout" and c.overall.n_cases == 5
