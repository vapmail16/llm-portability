"""Task profiles: how one task is run on one specific model.

Everything model-specific (model id, prompt wording, worked examples, parameters, output
strategy) lives here, so moving a task to a new model means producing a new profile — never
changing the app.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Literal

import yaml
from jinja2 import StrictUndefined
from jinja2.sandbox import SandboxedEnvironment
from pydantic import BaseModel, Field, PrivateAttr

from llmport.adapters.base import Message
from llmport.tasks import Task

OutputStrategy = Literal["json_schema", "prompted_json"]
ProfileStatus = Literal["draft", "candidate", "approved", "retired"]

_PROMPT_FILE_SUFFIXES = {".md", ".j2", ".jinja", ".txt"}
_env = SandboxedEnvironment(undefined=StrictUndefined, keep_trailing_newline=True, autoescape=False)


class ModelSpec(BaseModel):
    provider: str  # "fake", or any LiteLLM provider: openai, anthropic, azure, ollama_chat, ...
    id: str
    params: dict[str, Any] = Field(default_factory=dict)

    @property
    def litellm_name(self) -> str:
        return f"{self.provider}/{self.id}"


class FewShot(BaseModel):
    """A worked example shown to the model before the real input."""

    input: dict[str, Any]
    output: Any
    source_case_id: str | None = None  # ground-truth case it came from (dev split only)


class PromptSpec(BaseModel):
    system: str
    user_template: str
    few_shots: list[FewShot] = Field(default_factory=list)


class Profile(BaseModel):
    profile_id: str
    task: str
    model: ModelSpec
    prompt: PromptSpec
    # json_schema: native structured output / native tool calls; prompted_json: the schema is
    # described in the prompt only (models without native support). Both are validated after.
    output_strategy: OutputStrategy = "json_schema"
    status: ProfileStatus = "draft"
    parent_profile_id: str | None = None  # the profile this one was adapted from

    _base_dir: Path = PrivateAttr(default_factory=Path.cwd)

    @property
    def base_dir(self) -> Path:
        """Directory the profile was loaded from; relative references resolve against it."""
        return self._base_dir

    def with_base_dir(self, base_dir: Path) -> Profile:
        self._base_dir = base_dir
        return self

    def content(self) -> dict[str, Any]:
        """What defines the profile's behaviour (status excluded)."""
        data = self.model_dump(mode="json")
        data.pop("status")
        ref = data["model"]["params"].get("responder")
        if self.model.provider == "fake" and isinstance(ref, str):
            file_part, _, func = ref.rpartition(":")
            data["model"]["params"]["responder"] = f"{(self.base_dir / file_part).resolve()}:{func}"
        return data


def render(template: str, variables: dict[str, Any]) -> str:
    return _env.from_string(template).render(**variables)


def build_messages(task: Task, profile: Profile, case_input: dict[str, Any]) -> list[Message]:
    variables = {
        "task": task,
        "schema_json": json.dumps(task.schema, indent=2),
        "tools_json": json.dumps(task.neutral_tools() or [], indent=2),
    }
    messages = [Message("system", render(profile.prompt.system, variables))]
    for shot in profile.prompt.few_shots:
        messages.append(Message("user", render(profile.prompt.user_template, shot.input)))
        messages.append(Message("assistant", json.dumps(shot.output, ensure_ascii=False)))
    messages.append(Message("user", render(profile.prompt.user_template, case_input)))
    return messages


def _resolve_prompt(value: str, base_dir: Path) -> str:
    """A prompt is inline text, or a path (relative to the profile) to a prompt file."""
    if "\n" in value or Path(value).suffix not in _PROMPT_FILE_SUFFIXES:
        return value
    path = base_dir / value
    if not path.is_file():
        raise FileNotFoundError(f"prompt file not found: {path}")
    return path.read_text(encoding="utf-8")


def load_profile(path: str | Path) -> Profile:
    path = Path(path)
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    base_dir = path.parent
    prompt = data.get("prompt") or {}
    for key in ("system", "user_template"):
        if isinstance(prompt.get(key), str):
            prompt[key] = _resolve_prompt(prompt[key], base_dir)
    return Profile.model_validate(data).with_base_dir(base_dir)


class _Dumper(yaml.SafeDumper):
    pass


def _str_representer(dumper: yaml.SafeDumper, data: str) -> yaml.ScalarNode:
    return dumper.represent_scalar(
        "tag:yaml.org,2002:str", data, style="|" if "\n" in data else None
    )


_Dumper.add_representer(str, _str_representer)


def save_profile(profile: Profile, path: str | Path) -> Path:
    """Write a self-contained profile (prompts inline) that loads back identically."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = profile.model_dump(mode="json")
    ref = data["model"]["params"].get("responder")
    if profile.model.provider == "fake" and isinstance(ref, str):
        file_part, _, func = ref.rpartition(":")
        source = (profile.base_dir / file_part).resolve()
        rel = os.path.relpath(source, path.parent.resolve())
        data["model"]["params"]["responder"] = f"{rel}:{func}"
    path.write_text(
        yaml.dump(data, Dumper=_Dumper, sort_keys=False, allow_unicode=True, width=100),
        encoding="utf-8",
    )
    return path
