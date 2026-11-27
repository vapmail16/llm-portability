"""One adapter for every hosted or local provider LiteLLM supports.

LiteLLM is kept behind `ModelAdapter`, so it can be replaced without touching anything else.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from typing import Any

from llmport.adapters.base import AdapterError, Message, NeutralResponse, ToolCall


def _parse_arguments(raw: Any) -> Any:
    if isinstance(raw, str):
        try:
            return json.loads(raw)
        except ValueError:
            return raw  # kept as-is; schema validation will flag it
    return raw


class LiteLLMAdapter:
    def __init__(self, model_name: str, completion: Callable[..., Any] | None = None) -> None:
        self._model = model_name
        self._completion = completion  # injectable for tests

    def _get_completion(self) -> Callable[..., Any]:
        if self._completion is None:
            import litellm  # imported lazily: slow to import, not needed offline

            self._completion = litellm.completion
        return self._completion

    def generate(
        self,
        messages: list[Message],
        *,
        output_schema: dict[str, Any] | None,
        params: dict[str, Any],
        tools: list[dict[str, Any]] | None = None,
    ) -> NeutralResponse:
        kwargs = dict(params)
        if output_schema is not None:
            kwargs["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "output", "schema": output_schema, "strict": True},
            }
        if tools:
            kwargs["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": t["name"],
                        "description": t.get("description", ""),
                        "parameters": t["parameters"],
                    },
                }
                for t in tools
            ]
        completion = self._get_completion()
        start = time.perf_counter()
        try:
            response = completion(
                model=self._model,
                messages=[{"role": m.role, "content": m.content} for m in messages],
                **kwargs,
            )
        except Exception as exc:  # provider errors come in many types; normalise them
            raise AdapterError(f"{self._model}: {type(exc).__name__}: {exc}") from exc
        latency_ms = (time.perf_counter() - start) * 1000
        message = response.choices[0].message
        raw_calls = getattr(message, "tool_calls", None)
        tool_calls = (
            [ToolCall(c.function.name, _parse_arguments(c.function.arguments)) for c in raw_calls]
            if raw_calls
            else None
        )
        usage = getattr(response, "usage", None)
        return NeutralResponse(
            text=message.content or "",
            latency_ms=latency_ms,
            input_tokens=getattr(usage, "prompt_tokens", None),
            output_tokens=getattr(usage, "completion_tokens", None),
            tool_calls=tool_calls,
        )
