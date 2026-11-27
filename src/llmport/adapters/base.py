"""The neutral contract every model adapter implements. Provider SDKs never leak past it."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol


@dataclass(frozen=True)
class Message:
    role: str  # "system" | "user" | "assistant"
    content: str


@dataclass
class ToolCall:
    name: str
    arguments: Any  # parsed JSON object, or the raw string when the model sent invalid JSON


@dataclass
class NeutralResponse:
    text: str
    latency_ms: float
    input_tokens: int | None = None
    output_tokens: int | None = None
    tool_calls: list[ToolCall] | None = None


class AdapterError(RuntimeError):
    """A model call failed (network, rate limit, refusal, provider error)."""


class ModelAdapter(Protocol):
    def generate(
        self,
        messages: list[Message],
        *,
        output_schema: dict[str, Any] | None,
        params: dict[str, Any],
        tools: list[dict[str, Any]] | None = None,
    ) -> NeutralResponse: ...
