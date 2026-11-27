import json

import pytest

from llmport.adapters import AdapterError, FakeAdapter
from llmport.ground_truth import Case, GroundTruth
from llmport.profiles import Profile
from llmport.runner import run_eval
from llmport.tasks import Task

TASK = Task(
    name="t",
    output_schema={
        "type": "object",
        "additionalProperties": False,
        "required": ["name", "amount", "law"],
        "properties": {
            "name": {"type": "string"},
            "amount": {"type": "number"},
            "law": {"type": ["string", "null"]},
        },
    },
    critical_fields=["amount"],
)

PROFILE = Profile.model_validate(
    {
        "profile_id": "t@fake@v1",
        "task": "t",
        "model": {"provider": "fake", "id": "x"},
        "prompt": {"system": "Schema: {{ schema_json }}", "user_template": "{{ doc }}"},
        "output_strategy": "prompted_json",
    }
)


def _case(case_id, doc, expected, slices):
    return Case(
        case_id=case_id,
        task="t",
        gt_version="v1",
        input={"doc": doc},
        expected=expected,
        slices=slices,
    )


GT = GroundTruth(
    task="t",
    version="v1",
    cases=[
        _case("c1", "one", {"name": "A", "amount": 1, "law": None}, ["kind:x"]),
        _case("c2", "two", {"name": "B", "amount": 2, "law": "L"}, ["kind:y"]),
        _case("c3", "three", {"name": "C", "amount": 3, "law": "M"}, ["kind:y"]),
    ],
)


def responder(messages):
    doc = messages[1].content
    if doc == "one":  # right except an invented law
        return json.dumps({"name": "a", "amount": 1, "law": "Invented"})
    if doc == "two":
        raise AdapterError("rate limited")
    return json.dumps({"name": "C", "amount": 3, "law": "M"})


def test_metrics_overall():
    run = run_eval(TASK, PROFILE, GT, FakeAdapter(responder), max_repairs=0)
    m = run.metrics
    assert m.attempts == 3
    assert m.schema_validity == pytest.approx(2 / 3)
    assert m.field_accuracy == pytest.approx(5 / 9)
    assert m.critical_field_recall == pytest.approx(2 / 3)
    assert m.exact_match_rate == pytest.approx(1 / 3)
    assert m.hallucination_rate == pytest.approx(1.0)
    assert m.error_rate == pytest.approx(1 / 3)
    assert m.latency_p50_ms is not None


def test_metrics_per_slice():
    run = run_eval(TASK, PROFILE, GT, FakeAdapter(responder), max_repairs=0)
    assert set(run.slice_metrics) == {"kind:x", "kind:y"}
    assert run.slice_metrics["kind:x"].field_accuracy == pytest.approx(2 / 3)
    assert run.slice_metrics["kind:y"].attempts == 2
    assert run.slice_metrics["kind:y"].hallucination_rate is None  # no "not stated" fields


def test_error_is_recorded_not_raised():
    run = run_eval(TASK, PROFILE, GT, FakeAdapter(responder))
    failed = next(r for r in run.results if r.case_id == "c2")
    assert failed.error == "rate limited"
    assert failed.score.correct_count == 0


def test_repeats_run_each_case_n_times():
    run = run_eval(TASK, PROFILE, GT, FakeAdapter(responder), repeats=2)
    assert run.metrics.attempts == 6
    assert [(r.case_id, r.attempt) for r in run.results][:2] == [("c1", 0), ("c1", 1)]


def test_task_mismatch_is_refused():
    other = PROFILE.model_copy(update={"task": "other"})
    with pytest.raises(ValueError, match="task mismatch"):
        run_eval(TASK, other, GT, FakeAdapter(responder))


def test_save_writes_a_json_record(tmp_path):
    run = run_eval(TASK, PROFILE, GT, FakeAdapter(responder))
    path = run.save(tmp_path)
    data = json.loads(path.read_text())
    assert data["run_id"] == run.run_id
    assert data["gt_version"] == "v1"
    assert len(data["results"]) == 3
    assert "-t_fake_v1-" in run.run_id  # profile id made filename-safe
