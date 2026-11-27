import pytest

from helpers import make_gt, run_with
from llmport.compare import compare, failure_clusters, mcnemar_exact


def test_identical_runs_show_no_change():
    c = compare(run_with(), run_with(profile_id="t@other@v1"))
    m = c.overall.metrics["field_accuracy"]
    assert (m.baseline, m.candidate, m.delta) == (1.0, 1.0, 0.0)
    assert (m.ci_low, m.ci_high) == (0.0, 0.0)
    assert c.overall.metrics["exact_match_rate"].p_value == 1.0
    assert c.flips == [] and c.clusters == []
    assert set(c.slices) == {"kind:even", "kind:odd"}


def test_clear_regression_is_measured_and_explained():
    wrong = set(range(0, 20, 2))  # every even case gets the amount wrong
    c = compare(run_with(), run_with(wrong, profile_id="t@cand@v1"))
    m = c.overall.metrics["critical_field_recall"]
    assert m.delta == pytest.approx(-0.5)
    assert m.ci_high < 0  # confidently worse
    assert m.worse_by == pytest.approx(0.5) and m.worse_by_lower_bound > 0
    assert c.slices["kind:odd"].metrics["field_accuracy"].delta == 0
    assert c.slices["kind:even"].metrics["exact_match_rate"].candidate == 0
    assert c.overall.metrics["exact_match_rate"].p_value < 0.01
    assert {f.direction for f in c.flips} == {"regressed"} and len(c.flips) == 10
    assert c.flips[0].candidate_wrong == ["amount"]
    assert c.clusters[0].signature == "amount: wrong value"
    assert c.clusters[0].attempts == 10
    assert c.clusters[0].examples[0]["actual"] == -1


def test_improvements_are_flips_too():
    c = compare(run_with({1, 2}), run_with())
    assert [f.direction for f in c.flips] == ["improved", "improved"]
    assert c.overall.metrics["field_accuracy"].delta > 0


def test_repeats_are_aggregated_per_case():
    c = compare(run_with(repeats=2), run_with(repeats=2))
    assert c.overall.n_cases == 20 and c.overall.candidate_attempts == 40


def test_tokens_ratio():
    c = compare(run_with(tokens=10), run_with(tokens=15))
    assert c.operational.tokens_ratio == pytest.approx(1.5)
    assert compare(run_with(), run_with()).operational.tokens_ratio is None


def test_refuses_runs_on_different_ground_truth():
    with pytest.raises(ValueError, match="gt_version"):
        compare(run_with(), run_with(gt=make_gt(version="v2")))
    with pytest.raises(ValueError, match="different cases"):
        compare(run_with(), run_with(gt=make_gt(n=10)))
    with pytest.raises(ValueError, match="split"):
        compare(run_with(gt=make_gt().subset("dev")), run_with())


def test_mcnemar_exact():
    assert mcnemar_exact(0, 0) == 1.0
    assert mcnemar_exact(5, 0) == pytest.approx(2 / 32)
    assert mcnemar_exact(3, 3) == 1.0


def test_failure_clusters_cover_errors_and_schema():
    from helpers import TASK, make_profile
    from llmport.adapters import AdapterError, FakeAdapter
    from llmport.runner import run_eval

    def respond(messages):
        i = int(messages[-1].content.split("-")[1])
        if i == 0:
            raise AdapterError("boom")
        return '{"name": "x", "amount": "not a number"}'

    run = run_eval(TASK, make_profile(), make_gt(4), FakeAdapter(respond), max_repairs=0)
    signatures = {c.signature for c in failure_clusters(run)}
    assert "error: model call failed" in signatures
    assert "schema: amount" in signatures
    assert "name: wrong value" in signatures
