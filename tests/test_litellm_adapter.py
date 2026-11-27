from types import SimpleNamespace

import pytest

from llmport.adapters import AdapterError, LiteLLMAdapter, Message

SCHEMA = {"type": "object", "properties": {"a": {"type": "integer"}}}


def _response(content):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
        usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5),
    )


def test_sends_neutral_messages_schema_and_params():
    captured = {}

    def completion(**kwargs):
        captured.update(kwargs)
        return _response('{"a": 1}')

    adapter = LiteLLMAdapter("openai/some-model", completion=completion)
    resp = adapter.generate(
        [Message("system", "s"), Message("user", "u")],
        output_schema=SCHEMA,
        params={"temperature": 0},
    )
    assert captured["model"] == "openai/some-model"
    assert captured["messages"] == [
        {"role": "system", "content": "s"},
        {"role": "user", "content": "u"},
    ]
    assert captured["response_format"]["json_schema"]["schema"] == SCHEMA
    assert captured["temperature"] == 0
    assert (resp.text, resp.input_tokens, resp.output_tokens) == ('{"a": 1}', 10, 5)


def test_no_response_format_without_schema():
    captured = {}

    def completion(**kwargs):
        captured.update(kwargs)
        return _response(None)

    resp = LiteLLMAdapter("x/y", completion=completion).generate(
        [Message("user", "u")], output_schema=None, params={}
    )
    assert "response_format" not in captured
    assert resp.text == ""


def test_provider_errors_become_adapter_errors():
    def completion(**kwargs):
        raise TimeoutError("slow")

    with pytest.raises(AdapterError, match="x/y: TimeoutError: slow"):
        LiteLLMAdapter("x/y", completion=completion).generate(
            [Message("user", "u")], output_schema=None, params={}
        )
