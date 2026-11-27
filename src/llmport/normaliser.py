"""Turn any model's reply into validated output: parse, validate, one bounded repair."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from jsonschema import Draft202012Validator

from llmport.adapters.base import Message, ModelAdapter, NeutralResponse

NOT_JSON = "output is not valid JSON"
REPAIR_PROMPT = (
    "Your previous reply did not match the required JSON Schema:\n{errors}\n"
    "Reply again with only the corrected JSON object."
)
REPAIR_PREFIX = REPAIR_PROMPT.split(":")[0]
_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)


def extract_json(text: str) -> Any | None:
    """Parse JSON from a reply that may wrap it in a code fence or prose."""
    candidates = [text.strip(), *(m.strip() for m in _FENCE.findall(text))]
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        candidates.append(text[start : end + 1])
    for candidate in candidates:
        try:
            return json.loads(candidate)
        except ValueError:
            continue
    return None


def schema_errors(obj: Any, schema: dict[str, Any]) -> list[str]:
    validator = Draft202012Validator(schema)
    return sorted(
        f"{'/'.join(str(p) for p in err.path) or '<root>'}: {err.message}"
        for err in validator.iter_errors(obj)
    )


def parse_response(response: NeutralResponse, *, tool_mode: bool) -> Any | None:
    """The reply as a JSON value. In tool mode: {"tool_calls": [...]} from native calls or text."""
    if tool_mode:
        if response.tool_calls:
            return {
                "tool_calls": [
                    {"name": c.name, "arguments": c.arguments} for c in response.tool_calls
                ]
            }
        if not response.text.strip():
            return {"tool_calls": []}  # the model chose to call nothing
    return extract_json(response.text)


@dataclass
class NormalisedOutput:
    output: Any | None  # parsed JSON, kept even when it fails the schema (for field scoring)
    valid: bool
    errors: list[str]
    attempts: int
    responses: list[NeutralResponse] = field(default_factory=list)


def generate_validated(
    adapter: ModelAdapter,
    messages: list[Message],
    *,
    schema: dict[str, Any],
    params: dict[str, Any],
    use_native_schema: bool,
    tools: list[dict[str, Any]] | None = None,
    max_repairs: int = 1,
) -> NormalisedOutput:
    conversation = list(messages)
    responses: list[NeutralResponse] = []
    parsed: Any | None = None
    errors: list[str] = []
    for _ in range(max_repairs + 1):
        response = adapter.generate(
            conversation,
            output_schema=schema if use_native_schema and not tools else None,
            params=params,
            tools=tools if use_native_schema else None,
        )
        responses.append(response)
        parsed = parse_response(response, tool_mode=bool(tools))
        errors = [NOT_JSON] if parsed is None else schema_errors(parsed, schema)
        if not errors:
            return NormalisedOutput(parsed, True, [], len(responses), responses)
        said = json.dumps(parsed) if response.tool_calls else response.text
        conversation = [
            *conversation,
            Message("assistant", said),
            Message("user", REPAIR_PROMPT.format(errors="\n".join(f"- {e}" for e in errors))),
        ]
    return NormalisedOutput(parsed, False, errors, len(responses), responses)
