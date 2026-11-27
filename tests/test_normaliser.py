from llmport.adapters import FakeAdapter, Message, NeutralResponse
from llmport.normaliser import NOT_JSON, extract_json, generate_validated, schema_errors

SCHEMA = {
    "type": "object",
    "properties": {"a": {"type": "integer"}},
    "required": ["a"],
    "additionalProperties": False,
}


def test_extract_json_from_plain_fenced_and_prose_replies():
    assert extract_json('{"a": 1}') == {"a": 1}
    assert extract_json('Here you go:\n```json\n{"a": 2}\n```') == {"a": 2}
    assert extract_json('Sure! {"a": 3} Hope that helps.') == {"a": 3}
    assert extract_json("no json here") is None


def test_schema_errors_name_the_field():
    assert schema_errors({"a": "x"}, SCHEMA) == ["a: 'x' is not of type 'integer'"]
    assert schema_errors({"a": 1}, SCHEMA) == []


def test_one_repair_attempt_fixes_the_output():
    replies = iter(['{"a": "x"}', '{"a": 1}'])
    seen: list[list[Message]] = []

    def responder(messages):
        seen.append(list(messages))
        return next(replies)

    out = generate_validated(
        FakeAdapter(responder),
        [Message("user", "go")],
        schema=SCHEMA,
        params={},
        use_native_schema=False,
    )
    assert out.valid and out.output == {"a": 1} and out.attempts == 2
    repair = seen[1]
    assert repair[1] == Message("assistant", '{"a": "x"}')
    assert "a: 'x' is not of type 'integer'" in repair[2].content


def test_gives_up_after_max_repairs_and_keeps_errors():
    out = generate_validated(
        FakeAdapter(lambda m: "not json"),
        [Message("user", "go")],
        schema=SCHEMA,
        params={},
        use_native_schema=False,
        max_repairs=2,
    )
    assert not out.valid
    assert out.output is None
    assert out.attempts == 3
    assert out.errors == [NOT_JSON]


def test_invalid_but_parsed_output_is_kept_for_scoring():
    out = generate_validated(
        FakeAdapter(lambda m: '{"a": "x"}'),
        [Message("user", "go")],
        schema=SCHEMA,
        params={},
        use_native_schema=False,
        max_repairs=0,
    )
    assert not out.valid and out.output == {"a": "x"}


def test_native_schema_is_sent_only_for_the_json_schema_strategy():
    calls = []

    class Spy:
        def generate(self, messages, *, output_schema, params, tools=None):
            calls.append((output_schema, params))
            return NeutralResponse('{"a": 1}', 0.0)

    generate_validated(
        Spy(), [Message("user", "go")], schema=SCHEMA, params={"t": 0}, use_native_schema=True
    )
    generate_validated(
        Spy(), [Message("user", "go")], schema=SCHEMA, params={}, use_native_schema=False
    )
    assert calls == [(SCHEMA, {"t": 0}), (None, {})]
