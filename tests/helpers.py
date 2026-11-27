"""Small in-memory task / ground truth / profiles shared by tests."""

from __future__ import annotations

import json

from llmport.adapters import FakeAdapter, NeutralResponse
from llmport.ground_truth import Case, GroundTruth
from llmport.profiles import Profile
from llmport.runner import EvalRun, run_eval
from llmport.tasks import Task

TASK = Task(
    name="t",
    output_schema={
        "type": "object",
        "additionalProperties": False,
        "required": ["name", "amount"],
        "properties": {"name": {"type": "string"}, "amount": {"type": "number"}},
    },
    critical_fields=["amount"],
)


def make_gt(n: int = 20, version: str = "v1") -> GroundTruth:
    cases = [
        Case(
            case_id=f"c{i:03d}",
            task="t",
            gt_version=version,
            input={"doc": f"doc-{i}"},
            expected={"name": f"N{i}", "amount": i},
            slices=["kind:even" if i % 2 == 0 else "kind:odd"],
            split="holdout" if i % 4 == 3 else "dev",
        )
        for i in range(n)
    ]
    return GroundTruth(task="t", version=version, cases=cases)


def make_profile(profile_id: str = "t@fake@v1", **updates) -> Profile:
    data = {
        "profile_id": profile_id,
        "task": "t",
        "model": {"provider": "fake", "id": profile_id},
        "prompt": {"system": "Schema: {{ schema_json }}", "user_template": "{{ doc }}"},
        "output_strategy": "prompted_json",
    }
    data.update(updates)
    return Profile.model_validate(data)


def responder(wrong: set[int] = frozenset(), tokens: int = 0):
    """Answers correctly except for case numbers in `wrong` (wrong amount)."""

    def respond(messages):
        i = int(messages[-1].content.split("-")[1])
        amount = -1 if i in wrong else i
        text = json.dumps({"name": f"N{i}", "amount": amount})
        if tokens:
            return NeutralResponse(text, 0.0, input_tokens=tokens, output_tokens=tokens)
        return text

    return respond


def run_with(
    wrong: set[int] = frozenset(),
    gt: GroundTruth | None = None,
    profile_id: str = "t@fake@v1",
    tokens: int = 0,
    repeats: int = 1,
) -> EvalRun:
    return run_eval(
        TASK,
        make_profile(profile_id),
        gt or make_gt(),
        FakeAdapter(responder(wrong, tokens)),
        repeats=repeats,
    )
