"""The runtime portability layer: what the application calls.

    port = Portability(Registry("registry"), [load_task("task.yaml")])
    result = port.run("extract_loan_terms", {"document_text": ...}, routing_key=customer_id)
    result.output      # validated against the task's output schema
    result.profile_id  # which profile (and so which model) produced it

The application names a task, never a model. A promote or rollback in the registry takes
effect within `cache_ttl_s` seconds, with no redeploy.
"""

from __future__ import annotations

import hashlib
import random
import threading
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any

from llmport.adapters import ModelAdapter, build_adapter, generation_params
from llmport.normaliser import generate_validated
from llmport.profiles import Profile, build_messages
from llmport.registry import Registry
from llmport.tasks import Task


class NoActiveProfileError(RuntimeError):
    pass


class OutputInvalidError(RuntimeError):
    def __init__(self, profile_id: str, errors: list[str], output: Any) -> None:
        super().__init__(f"{profile_id}: output failed validation: {errors}")
        self.profile_id, self.errors, self.output = profile_id, errors, output


@dataclass
class RunResult:
    output: Any
    profile_id: str
    model: str
    canary: bool
    model_calls: int
    latency_ms: float
    input_tokens: int
    output_tokens: int


class Portability:
    def __init__(
        self,
        registry: Registry,
        tasks: Iterable[Task],
        *,
        cache_ttl_s: float = 5.0,
        max_repairs: int = 1,
        adapter_for: Callable[[Profile], ModelAdapter] = build_adapter,
        on_result: Callable[[str, RunResult], None] | None = None,
    ) -> None:
        self.registry = registry
        self.tasks = {t.name: t for t in tasks}
        self.cache_ttl_s = cache_ttl_s
        self.max_repairs = max_repairs
        self.adapter_for = adapter_for
        self.on_result = on_result  # telemetry hook: (task, result)
        self._lock = threading.Lock()
        self._state: dict[str, Any] | None = None
        self._state_loaded_at = 0.0
        self._profiles: dict[str, tuple[Profile, ModelAdapter]] = {}

    def _routing(self, task: str) -> dict[str, Any]:
        with self._lock:
            now = time.monotonic()
            if self._state is None or now - self._state_loaded_at >= self.cache_ttl_s:
                self._state = self.registry.state()
                self._state_loaded_at = now
            return self._state["tasks"].get(task) or {}

    def _profile(self, profile_id: str) -> tuple[Profile, ModelAdapter]:
        with self._lock:
            cached = self._profiles.get(profile_id)
        if cached is None:
            profile = self.registry.load_profile(profile_id)
            cached = (profile, self.adapter_for(profile))
            with self._lock:
                self._profiles[profile_id] = cached
        return cached

    @staticmethod
    def _bucket(routing_key: str | None) -> float:
        if routing_key is None:
            return random.random() * 100
        digest = hashlib.sha256(routing_key.encode()).digest()
        return int.from_bytes(digest[:8], "big") / 2**64 * 100

    def resolve(self, task: str, routing_key: str | None = None) -> tuple[str, bool]:
        """(profile_id, is_canary). The same routing key always lands on the same side."""
        routing = self._routing(task)
        active = routing.get("active")
        if active is None:
            raise NoActiveProfileError(f"task {task!r} has no active profile")
        canary, pct = routing.get("canary"), routing.get("canary_pct", 0)
        if canary and pct > 0 and self._bucket(routing_key) < pct:
            return canary, True
        return active, False

    def run(
        self, task_name: str, task_input: dict[str, Any], *, routing_key: str | None = None
    ) -> RunResult:
        task = self.tasks.get(task_name)
        if task is None:
            raise KeyError(f"unknown task {task_name!r}")
        profile_id, is_canary = self.resolve(task_name, routing_key)
        profile, adapter = self._profile(profile_id)
        norm = generate_validated(
            adapter,
            build_messages(task, profile, task_input),
            schema=task.schema,
            params=generation_params(profile),
            use_native_schema=profile.output_strategy == "json_schema",
            tools=task.neutral_tools(),
            max_repairs=self.max_repairs,
        )
        result = RunResult(
            output=norm.output,
            profile_id=profile_id,
            model=profile.model.litellm_name,
            canary=is_canary,
            model_calls=norm.attempts,
            latency_ms=sum(r.latency_ms for r in norm.responses),
            input_tokens=sum(r.input_tokens or 0 for r in norm.responses),
            output_tokens=sum(r.output_tokens or 0 for r in norm.responses),
        )
        if self.on_result:
            self.on_result(task_name, result)
        if not norm.valid:
            raise OutputInvalidError(profile_id, norm.errors, norm.output)
        return result
