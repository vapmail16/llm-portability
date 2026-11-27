"""Tool-calling tasks: generated schema, native and prompted tool calls, nested scoring."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from llmport.adapters import FakeAdapter, LiteLLMAdapter, Message, NeutralResponse, ToolCall
from llmport.ground_truth import load_ground_truth
from llmport.normaliser import generate_validated
from llmport.profiles import load_profile
from llmport.runner import run_eval
from llmport.scorers import flatten, score_case
from llmport.tasks import Task, load_task

EXAMPLE = Path(__file__).parents[1] / "examples" / "support_routing"
TOOL = {
    "name": "route",
    "parameters": {
        "type": "object",
        "additionalProperties": False,
        "required": ["queue"],
        "properties": {"queue": {"type": "string", "enum": ["a", "b"]}},
    },
}
TASK = Task(name="r", tools=[TOOL], critical_fields=["tool_calls"])


def test_tool_task_gets_a_generated_schema():
    assert TASK.fields == ["tool_calls"]
    assert TASK.neutral_tools()[0]["name"] == "route"
    with pytest.raises(ValueError, match="omit it"):
        Task(name="r", tools=[TOOL], output_schema={"type": "object"})
    with pytest.raises(ValueError, match="duplicate tool"):
        Task(name="r", tools=[TOOL, TOOL])
    with pytest.raises(ValueError, match="output_schema is required"):
        Task(name="r")


def _validated(reply, native=True, max_repairs=0):
    return generate_validated(
        FakeAdapter(reply),
        [Message("user", "hi")],
        schema=TASK.schema,
        params={},
        use_native_schema=native,
        tools=TASK.neutral_tools(),
        max_repairs=max_repairs,
    )


def test_native_tool_calls_are_validated():
    out = _validated(
        lambda m: NeutralResponse("", 0, tool_calls=[ToolCall("route", {"queue": "a"})])
    )
    assert out.valid and out.output == {
        "tool_calls": [{"name": "route", "arguments": {"queue": "a"}}]
    }


def test_no_call_and_prompted_json():
    assert _validated(lambda m: "").output == {"tool_calls": []}
    out = _validated(
        lambda m: '{"tool_calls": [{"name": "route", "arguments": {"queue": "b"}}]}', native=False
    )
    assert out.valid


def test_bad_arguments_trigger_a_repair():
    replies = iter(
        [
            NeutralResponse("", 0, tool_calls=[ToolCall("route", {"queue": "zzz"})]),
            NeutralResponse("", 0, tool_calls=[ToolCall("route", {"queue": "a"})]),
        ]
    )
    seen = []

    def reply(messages):
        seen.append(messages)
        return next(replies)

    out = _validated(reply, max_repairs=1)
    assert out.valid and out.attempts == 2
    assert '"zzz"' in seen[1][-2].content  # the bad call is echoed back as JSON


def test_litellm_sends_tools_and_parses_calls():
    captured = {}

    def completion(**kwargs):
        captured.update(kwargs)
        call = SimpleNamespace(function=SimpleNamespace(name="route", arguments='{"queue": "a"}'))
        bad = SimpleNamespace(function=SimpleNamespace(name="route", arguments="{oops"))
        message = SimpleNamespace(content=None, tool_calls=[call, bad])
        return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=None)

    resp = LiteLLMAdapter("x/y", completion=completion).generate(
        [Message("user", "u")], output_schema=None, params={}, tools=TASK.neutral_tools()
    )
    assert captured["tools"][0] == {
        "type": "function",
        "function": {"name": "route", "description": "", "parameters": TOOL["parameters"]},
    }
    assert "response_format" not in captured
    assert resp.tool_calls == [ToolCall("route", {"queue": "a"}), ToolCall("route", "{oops")]


def test_flatten_and_nested_scoring():
    expected = {"tool_calls": [{"name": "route", "arguments": {"queue": "a"}}]}
    assert flatten(expected) == {
        "tool_calls[#count]": 1,
        "tool_calls[0].name": "route",
        "tool_calls[0].arguments.queue": "a",
    }
    extra_call = {"tool_calls": [expected["tool_calls"][0], {"name": "route", "arguments": {}}]}
    score = score_case(expected, extra_call, schema_valid=True, critical_fields=["tool_calls"])
    assert [f.correct for f in score.fields] == [False, True, True]
    assert score.critical_total == 3


def test_support_routing_example_runs_offline():
    run = run_eval(
        load_task(EXAMPLE / "task.yaml"),
        load_profile(EXAMPLE / "profiles" / "fake.yaml"),
        load_ground_truth(EXAMPLE / "ground_truth.jsonl"),
    )
    assert run.metrics.schema_validity == 1.0
    assert run.metrics.exact_match_rate == pytest.approx(11 / 12)  # misroutes msg-0003
    wrong = [r.case_id for r in run.results if not r.score.exact_match]
    assert wrong == ["msg-0003"]


def test_tool_call_order_does_not_matter_by_default():
    route = {"name": "route", "arguments": {"queue": "a"}}
    escalate = {"name": "escalate", "arguments": {"reason": "complaint"}}
    expected = {"tool_calls": [route, escalate]}
    swapped = {"tool_calls": [escalate, route]}
    unordered = score_case(
        expected,
        swapped,
        schema_valid=True,
        critical_fields=["tool_calls"],
        unordered_fields=["tool_calls"],
    )
    assert unordered.exact_match
    ordered = score_case(expected, swapped, schema_valid=True, critical_fields=["tool_calls"])
    assert not ordered.exact_match


def test_task_declares_which_lists_are_unordered():
    assert TASK.unordered_fields == ["tool_calls"]
    strict = Task(name="r", tools=[TOOL], tool_call_order="exact")
    assert strict.unordered_fields == []
    assert Task(name="x", output_schema={"type": "object"}).unordered_fields == []
