"""The shipped example runs offline end to end and shows slice-specific failures."""

import importlib.util
from pathlib import Path

import pytest
from typer.testing import CliRunner

from llmport.cli import app
from llmport.ground_truth import load_ground_truth
from llmport.profiles import load_profile
from llmport.runner import run_eval
from llmport.tasks import load_task

EXAMPLE = Path(__file__).parents[1] / "examples" / "loan_terms"


def _generator():
    spec = importlib.util.spec_from_file_location("gen", EXAMPLE / "generate_ground_truth.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_committed_ground_truth_matches_the_generator():
    gen = _generator()
    assert (EXAMPLE / "ground_truth.jsonl").read_text() == gen.to_jsonl(gen.build_cases())


@pytest.fixture(scope="module")
def fake_run():
    return run_eval(
        load_task(EXAMPLE / "task.yaml"),
        load_profile(EXAMPLE / "profiles" / "fake.yaml"),
        load_ground_truth(EXAMPLE / "ground_truth.jsonl"),
    )


def test_fake_model_is_perfect_on_structured_styles(fake_run):
    for style in ("template:formal", "template:term_sheet"):
        m = fake_run.slice_metrics[style]
        assert m.field_accuracy == 1.0, style
        assert m.schema_validity == 1.0, style


def test_fake_model_breaks_on_letters(fake_run):
    letters = fake_run.slice_metrics["template:letter"]
    assert letters.schema_validity == 0.0  # dd/mm/yyyy dates fail the schema
    assert letters.critical_field_recall < 1.0
    assert letters.hallucination_rate > 0
    assert fake_run.metrics.field_accuracy < 1.0
    # Letters state no governing law; the fake invents one every time.
    law_results = [
        f
        for r in fake_run.results
        if "template:letter" in r.slices
        for f in r.score.fields
        if f.field == "governing_law"
    ]
    assert law_results and all(f.hallucinated for f in law_results)


def test_cli_eval_prints_report_and_saves_run(tmp_path):
    result = CliRunner().invoke(
        app,
        [
            "eval",
            "--task",
            str(EXAMPLE / "task.yaml"),
            "--profile",
            str(EXAMPLE / "profiles" / "fake.yaml"),
            "--ground-truth",
            str(EXAMPLE / "ground_truth.jsonl"),
            "--out",
            str(tmp_path),
        ],
    )
    assert result.exit_code == 0, result.output
    assert "Field accuracy" in result.output
    assert "template:letter" in result.output
    assert len(list(tmp_path.glob("*.json"))) == 1


def test_complex_ground_truth_matches_generator_and_schema():
    spec = importlib.util.spec_from_file_location(
        "gen_complex", EXAMPLE / "generate_complex_ground_truth.py"
    )
    gen = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gen)
    committed = (EXAMPLE / "ground_truth_complex.jsonl").read_text()
    assert committed == gen.to_jsonl(gen.build_cases())

    from llmport.normaliser import schema_errors

    task = load_task(EXAMPLE / "task.yaml")
    gt = load_ground_truth(EXAMPLE / "ground_truth_complex.jsonl")
    assert len(gt.cases) == 48 and len(gt.subset("holdout").cases) == 12
    assert len({c.slices[0] for c in gt.cases}) == 12
    assert all(schema_errors(c.expected, task.schema) == [] for c in gt.cases)
