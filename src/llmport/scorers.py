"""Deterministic field-level scoring against ground truth.

Nested outputs (objects, lists, tool calls) are flattened to paths such as
`tool_calls[0].arguments.queue` plus `tool_calls[#count]`, and every leaf is scored.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Any

from llmport.tasks import root_field


@dataclass
class FieldResult:
    field: str
    expected: Any
    actual: Any
    correct: bool
    critical: bool
    hallucinated: bool  # ground truth says "not stated" (null) but the model gave a value


@dataclass
class CaseScore:
    schema_valid: bool
    fields: list[FieldResult]

    @property
    def total(self) -> int:
        return len(self.fields)

    @property
    def correct_count(self) -> int:
        return sum(f.correct for f in self.fields)

    @property
    def critical_total(self) -> int:
        return sum(f.critical for f in self.fields)

    @property
    def critical_correct(self) -> int:
        return sum(f.critical and f.correct for f in self.fields)

    @property
    def null_expected_count(self) -> int:
        return sum(f.expected is None for f in self.fields)

    @property
    def hallucinated_count(self) -> int:
        return sum(f.hallucinated for f in self.fields)

    @property
    def exact_match(self) -> bool:
        return self.correct_count == self.total


def _as_number(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int | float):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value.replace(",", "").replace("%", "").strip())
        except ValueError:
            return None
    return None


def normalise(value: Any) -> Any:
    """Case- and whitespace-insensitive strings; recurse into lists and dicts."""
    if isinstance(value, str):
        return " ".join(value.split()).casefold()
    if isinstance(value, list):
        return [normalise(v) for v in value]
    if isinstance(value, dict):
        return {k: normalise(v) for k, v in value.items()}
    return value


def values_match(expected: Any, actual: Any) -> bool:
    if expected is None:
        return actual is None or (isinstance(actual, str) and not actual.strip())
    if actual is None:
        return False
    if isinstance(expected, int | float) and not isinstance(expected, bool):
        number = _as_number(actual)
        return number is not None and math.isclose(float(expected), number, abs_tol=1e-9)
    return normalise(expected) == normalise(actual)


def flatten(value: Any, prefix: str = "") -> dict[str, Any]:
    """{"a": {"b": 1}, "c": [x]} -> {"a.b": 1, "c[#count]": 1, "c[0]": x}."""
    out: dict[str, Any] = {}
    if isinstance(value, dict) and (value or not prefix):
        for key, item in value.items():
            out.update(flatten(item, f"{prefix}.{key}" if prefix else str(key)))
    elif isinstance(value, list):
        out[f"{prefix}[#count]"] = len(value)
        for i, item in enumerate(value):
            out.update(flatten(item, f"{prefix}[{i}]"))
    else:
        out[prefix] = value
    return out


def _canonical_order(value: Any, unordered_fields: list[str]) -> Any:
    """Sort the named top-level lists so that order does not affect scoring."""
    if not isinstance(value, dict) or not unordered_fields:
        return value
    out = dict(value)
    for name in unordered_fields:
        if isinstance(out.get(name), list):
            out[name] = sorted(
                out[name], key=lambda item: json.dumps(normalise(item), sort_keys=True, default=str)
            )
    return out


def score_case(
    expected: dict[str, Any],
    output: Any | None,
    *,
    schema_valid: bool,
    critical_fields: list[str],
    unordered_fields: list[str] | None = None,
) -> CaseScore:
    """Score each expected leaf. Output that is not a JSON object scores nothing correct.

    Lists named in `unordered_fields` (e.g. independent tool calls) are compared as sets.
    """
    unordered = unordered_fields or []
    expected = _canonical_order(expected, unordered)
    is_object = isinstance(output, dict)
    actual_flat = flatten(_canonical_order(output, unordered)) if is_object else {}
    critical_roots = {root_field(f) for f in critical_fields}
    results = []
    for path, exp in flatten(expected).items():
        actual = actual_flat.get(path)
        correct = is_object and values_match(exp, actual)
        results.append(
            FieldResult(
                field=path,
                expected=exp,
                actual=actual,
                correct=correct,
                critical=root_field(path) in critical_roots,
                hallucinated=is_object and exp is None and not correct,
            )
        )
    return CaseScore(schema_valid=schema_valid, fields=results)
