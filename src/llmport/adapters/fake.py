"""An offline adapter driven by a Python function: tests and demos with no API key or spend."""

from __future__ import annotations

import importlib.util
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from llmport.adapters.base import Message, NeutralResponse

# A responder returns the reply text, or a full NeutralResponse (e.g. to return tool calls).
Responder = Callable[[list[Message]], "str | NeutralResponse"]


class FakeAdapter:
    def __init__(self, responder: Responder) -> None:
        self._responder = responder

    def generate(
        self,
        messages: list[Message],
        *,
        output_schema: dict[str, Any] | None = None,
        params: dict[str, Any] | None = None,
        tools: list[dict[str, Any]] | None = None,
    ) -> NeutralResponse:
        start = time.perf_counter()
        reply = self._responder(messages)
        latency_ms = (time.perf_counter() - start) * 1000
        if isinstance(reply, NeutralResponse):
            if not reply.latency_ms:
                reply.latency_ms = latency_ms
            return reply
        return NeutralResponse(text=reply, latency_ms=latency_ms)


def load_responder(ref: str, base_dir: Path) -> Responder:
    """Load `<file.py>:<function>`, the file relative to `base_dir`."""
    file_part, sep, func_name = ref.rpartition(":")
    if not sep or not file_part or not func_name:
        raise ValueError(f"responder must look like '<file.py>:<function>', got {ref!r}")
    path = (base_dir / file_part).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"responder file not found: {path}")
    spec = importlib.util.spec_from_file_location(f"llmport_responder_{path.stem}", path)
    if spec is None or spec.loader is None:
        raise ValueError(f"cannot load responder module {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    func = getattr(module, func_name, None)
    if not callable(func):
        raise ValueError(f"{path} has no function {func_name!r}")
    return func
