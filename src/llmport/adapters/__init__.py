"""Model adapters and the factory that picks one for a profile."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from llmport.adapters.base import AdapterError, Message, ModelAdapter, NeutralResponse, ToolCall
from llmport.adapters.fake import FakeAdapter, load_responder
from llmport.adapters.litellm_adapter import LiteLLMAdapter

if TYPE_CHECKING:
    from llmport.profiles import Profile

# Keys in profile.model.params that configure the adapter rather than the model call.
_ADAPTER_ONLY_PARAMS = {"responder"}

__all__ = [
    "AdapterError",
    "FakeAdapter",
    "LiteLLMAdapter",
    "Message",
    "ModelAdapter",
    "NeutralResponse",
    "ToolCall",
    "build_adapter",
    "generation_params",
]


def build_adapter(profile: Profile) -> ModelAdapter:
    spec = profile.model
    if spec.provider == "fake":
        ref = spec.params.get("responder")
        if not isinstance(ref, str):
            raise ValueError("provider 'fake' needs params.responder: '<file.py>:<function>'")
        return FakeAdapter(load_responder(ref, profile.base_dir))
    return LiteLLMAdapter(spec.litellm_name)


def generation_params(profile: Profile) -> dict[str, Any]:
    return {k: v for k, v in profile.model.params.items() if k not in _ADAPTER_ONLY_PARAMS}
