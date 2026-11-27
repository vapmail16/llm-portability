import json

import pytest

from llmport.ground_truth import load_ground_truth


def _case(case_id="c1", version="v1", task="t"):
    return {
        "case_id": case_id,
        "task": task,
        "gt_version": version,
        "input": {"x": 1},
        "expected": {"y": 2},
        "slices": ["s:a"],
    }


def _write(tmp_path, rows, extra=""):
    path = tmp_path / "gt.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows) + extra)
    return path


def test_loads_cases_and_version(tmp_path):
    gt = load_ground_truth(_write(tmp_path, [_case("c1"), _case("c2")], extra="\n"))
    assert (gt.task, gt.version) == ("t", "v1")
    assert [c.case_id for c in gt.cases] == ["c1", "c2"]


def test_rejects_mixed_versions(tmp_path):
    with pytest.raises(ValueError, match="gt_version"):
        load_ground_truth(_write(tmp_path, [_case("c1"), _case("c2", version="v2")]))


def test_rejects_mixed_tasks(tmp_path):
    with pytest.raises(ValueError, match="task"):
        load_ground_truth(_write(tmp_path, [_case("c1"), _case("c2", task="other")]))


def test_rejects_duplicate_ids(tmp_path):
    with pytest.raises(ValueError, match="duplicate case_id"):
        load_ground_truth(_write(tmp_path, [_case("c1"), _case("c1")]))


def test_reports_the_bad_line(tmp_path):
    with pytest.raises(ValueError, match=r"gt.jsonl:2"):
        load_ground_truth(_write(tmp_path, [_case("c1")], extra="{not json\n"))


def test_rejects_empty_file(tmp_path):
    with pytest.raises(ValueError, match="no cases"):
        load_ground_truth(_write(tmp_path, []))
