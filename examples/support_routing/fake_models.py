"""Offline keyword "model" that answers with native tool calls. Rule-based, deliberately
imperfect (it checks billing words before account words, so "can't log in ... payment" goes
to billing)."""

from __future__ import annotations

from llmport.adapters.base import NeutralResponse, ToolCall
from llmport.normaliser import REPAIR_PREFIX

_QUEUES = [
    ("billing", ["charged", "invoice", "fees", "payment", "overcharged"]),
    ("technical", ["crash", "error", "website", "down", "upload"]),
    ("account", ["log in", "login", "email address", "close my account"]),
]
_ESCALATIONS = [
    ("legal_threat", ["solicitor", "lawyer", "court"]),
    ("vulnerable_customer", ["died", "bereave", "can't manage"]),
    ("complaint", ["complaint", "ombudsman"]),
]
_URGENT = ["urgent", "now", "today", "tomorrow", "!"]


def keyword_router(messages) -> NeutralResponse:
    text = next(
        m.content
        for m in reversed(messages)
        if m.role == "user" and not m.content.startswith(REPAIR_PREFIX)
    ).lower()
    queue = next((q for q, words in _QUEUES if any(w in text for w in words)), "account")
    reason = next((r for r, words in _ESCALATIONS if any(w in text for w in words)), None)
    priority = "high" if reason or any(w in text for w in _URGENT) else "low"
    calls = [ToolCall("route_ticket", {"queue": queue, "priority": priority})]
    if reason:
        calls.append(ToolCall("escalate_to_human", {"reason": reason}))
    return NeutralResponse(text="", latency_ms=0.0, tool_calls=calls)
