"""Cerebras Inference Chat Completions (OpenAI format), streamed.

Default model: `cerebras:inkling-2-small` (Thinking Machines Lab multimodal MoE
model hosted on Cerebras Inference). Accepts text and base64 JPEG/PNG images.
"""

from __future__ import annotations

from typing import Sequence

from .base import Frame, Message, ProviderError
from .openai_compatible import OpenAICompatibleProvider

BASE_URL = "https://api.cerebras.ai/v1"
KEY_ENV = "CEREBRAS_API_KEY"
# Reasoning tokens count against max_completion_tokens on Cerebras. When
# reasoning is enabled, add headroom so a 600-token turn does not exhaust its
# budget thinking before writing a command line.
REASONING_HEADROOM = 2048
# Cerebras models that reject reasoning_effort="none".
_REASONING_REQUIRED_PREFIXES = ("gpt-oss-", "kimi-k3", "zai-glm-")


def _requires_reasoning(model: str) -> bool:
    leaf = model.rsplit("/", 1)[-1].lower()
    return leaf.startswith(_REASONING_REQUIRED_PREFIXES)


class CerebrasProvider(OpenAICompatibleProvider):
    vendor = "cerebras"

    def __init__(self, model: str, api_key: str | None, base_url: str, reasoning_effort: str = ""):
        super().__init__(model, api_key, base_url, reasoning_effort=reasoning_effort)

    def headers(self) -> dict[str, str]:
        if not self._key:
            raise ProviderError(f"no Cerebras API key (set {KEY_ENV})")
        return super().headers()

    def payload(self, messages: list[Message], images: Sequence[Frame], max_tokens: int) -> dict:
        p = super().payload(messages, images, max_tokens)
        # Cerebras enforces strict schema validation: stream_options is not part
        # of ChatCompletionRequest (usage is streamed on the final chunk), and
        # max_completion_tokens is the primary token-limit field.
        p.pop("stream_options", None)
        budget = p.pop("max_tokens")
        effort = self.reasoning_effort or ("low" if _requires_reasoning(self.model) else "none")
        p["reasoning_effort"] = effort
        p["max_completion_tokens"] = budget if effort == "none" else budget + REASONING_HEADROOM
        return p


def create(model: str, config) -> CerebrasProvider:
    return CerebrasProvider(
        model,
        config.api_key("cerebras"),
        config.base_url("cerebras") or BASE_URL,
        reasoning_effort=config.reasoning_effort,
    )
