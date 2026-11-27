"""Tasks: model-independent units of AI behaviour that an application depends on."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Literal

import yaml
from jsonschema import Draft202012Validator
from jsonschema.exceptions import SchemaError
from pydantic import BaseModel, Field, model_validator


def _check_schema(schema: dict[str, Any], what: str) -> None:
    try:
        Draft202012Validator.check_schema(schema)
    except SchemaError as exc:
        raise ValueError(f"{what} is not a valid JSON Schema: {exc.message}") from exc


class ToolSpec(BaseModel):
    """A tool the model may call, in a provider-neutral form."""

    name: str
    description: str = ""
    parameters: dict[str, Any] = Field(default_factory=lambda: {"type": "object", "properties": {}})


def tool_calls_schema(tools: list[ToolSpec]) -> dict[str, Any]:
    """The output of a tool-calling task: {"tool_calls": [{"name", "arguments"}, ...]}."""
    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["tool_calls"],
        "properties": {
            "tool_calls": {
                "type": "array",
                "items": {
                    "oneOf": [
                        {
                            "type": "object",
                            "additionalProperties": False,
                            "required": ["name", "arguments"],
                            "properties": {
                                "name": {"const": tool.name},
                                "arguments": tool.parameters,
                            },
                        }
                        for tool in tools
                    ]
                },
            }
        },
    }


class Task(BaseModel):
    """What the application asks for, independent of any model.

    The output schema is the contract: every model, prompt and profile for this task must
    produce output that validates against it. A task with `tools` gets a generated schema
    describing the tool calls it should make.
    """

    name: str
    description: str = ""
    output_schema: dict[str, Any] | None = None
    critical_fields: list[str] = Field(default_factory=list)
    tools: list[ToolSpec] = Field(default_factory=list)
    # "any": tool calls are scored as a set (independent actions); "exact": order matters.
    tool_call_order: Literal["any", "exact"] = "any"

    @model_validator(mode="after")
    def _check(self) -> Task:
        if self.tools:
            names = [t.name for t in self.tools]
            if len(set(names)) != len(names):
                raise ValueError(f"duplicate tool names: {names}")
            for tool in self.tools:
                _check_schema(tool.parameters, f"parameters of tool {tool.name!r}")
            generated = tool_calls_schema(self.tools)
            if self.output_schema not in (None, generated):
                raise ValueError("a task with tools gets a generated output_schema; omit it")
            self.output_schema = generated
        elif self.output_schema is None:
            raise ValueError("output_schema is required unless the task defines tools")
        _check_schema(self.output_schema, "output_schema")
        missing = [f for f in self.critical_fields if root_field(f) not in self.fields]
        if missing:
            raise ValueError(f"critical_fields not in output_schema properties: {missing}")
        return self

    @property
    def fields(self) -> list[str]:
        return list((self.output_schema or {}).get("properties", {}))

    @property
    def schema(self) -> dict[str, Any]:
        assert self.output_schema is not None  # guaranteed by the validator
        return self.output_schema

    def neutral_tools(self) -> list[dict[str, Any]] | None:
        return [t.model_dump() for t in self.tools] or None

    @property
    def unordered_fields(self) -> list[str]:
        """Output lists scored regardless of order."""
        return ["tool_calls"] if self.tools and self.tool_call_order == "any" else []


def root_field(path: str) -> str:
    """`tool_calls[0].name` -> `tool_calls`."""
    return re.split(r"[.\[]", path, maxsplit=1)[0]


def load_task(path: str | Path) -> Task:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return Task.model_validate(data)
