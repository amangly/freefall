"""Cerebras Inference Chat Completions (OpenAI format), streamed.

Default model: `cerebras:inkling-2-small` (Thinking Machines Lab multimodal MoE
model hosted on Cerebras Inference). Accepts text and base64 JPEG/PNG images.

Inkling 2 Small is trained as a strict tool-calling agent: given Freefall's
planner prompt without a tool, it attempts to emit actions on a tool channel
and returns empty text content. On planner turns (a system prompt starting with
"You are Freefall"), this adapter exposes a single strict `freefall_commands`
tool that returns `{"lines": [...]}` — the same pattern `chatgpt.py` uses for
Codex — and yields each command line as plain text for Freefall's LineParser
and safety gate. Non-planner calls (`doctor --ping`, `StructuredDecider`, plain
chat) stay plain streaming text with reasoning off by default.
"""

from __future__ import annotations

import json
from typing import Any, AsyncIterator, Sequence

from ..redact import redact_provider_text
from ._http import sse_json
from .base import Frame, Message, ProviderError, StreamTiming, ToolSpec
from .openai_compatible import OpenAICompatibleProvider

BASE_URL = "https://api.cerebras.ai/v1"
KEY_ENV = "CEREBRAS_API_KEY"
# Reasoning tokens count against max_completion_tokens on Cerebras. When
# reasoning is enabled, add headroom so a 600-token turn does not exhaust its
# budget thinking before writing commands.
REASONING_HEADROOM = 2048
# Cerebras models that reject reasoning_effort="none".
_REASONING_REQUIRED_PREFIXES = ("gpt-oss-", "kimi-k3", "zai-glm-")

TOOL_NAME = "freefall_commands"
TOOL_SPEC: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": TOOL_NAME,
        "description": (
            "Emit the next Freefall command lines for this turn, one command per string "
            '(for example: open "Calculator", press cmd+t, click 412 230, type "hello", '
            'say "Hi", answer "...", done "summary"). Every line passes Freefall\'s safety gate.'
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "lines": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Freefall command lines to run in order, one command per string.",
                }
            },
            "required": ["lines"],
            "additionalProperties": False,
        },
        "strict": True,
    },
}
TOOL_PREAMBLE = (
    f"Deliver this turn's Freefall command lines by calling the `{TOOL_NAME}` tool once with all of them "
    "(as the `lines` array). Do not reply with plain text.\n\n"
)


def _requires_reasoning(model: str) -> bool:
    leaf = model.rsplit("/", 1)[-1].lower()
    return leaf.startswith(_REASONING_REQUIRED_PREFIXES)


def _is_planner_prompt(messages: Sequence[Message]) -> bool:
    return any(m.role == "system" and m.content.lstrip().startswith("You are Freefall") for m in messages)


def _extract_command_lines(arguments: str) -> list[str]:
    try:
        data = json.loads(arguments) if arguments.strip() else {}
    except json.JSONDecodeError:
        return []
    if not isinstance(data, dict):
        return []
    raw = data.get("lines")
    if not isinstance(raw, list):
        raw = data.get("commands")
    if not isinstance(raw, list):
        return []
    return [line.strip() for line in raw if isinstance(line, str) and line.strip()]


class CerebrasProvider(OpenAICompatibleProvider):
    vendor = "cerebras"

    def __init__(self, model: str, api_key: str | None, base_url: str, reasoning_effort: str = ""):
        super().__init__(model, api_key, base_url, reasoning_effort=reasoning_effort)

    def headers(self) -> dict[str, str]:
        if not self._key:
            raise ProviderError(f"no Cerebras API key (set {KEY_ENV})")
        return super().headers()

    def payload(self, messages: list[Message], images: Sequence[Frame], max_tokens: int) -> dict:
        planner = _is_planner_prompt(messages)
        if planner:
            msgs = list(messages)
            for i, m in enumerate(msgs):
                if m.role == "system":
                    msgs[i] = Message("system", TOOL_PREAMBLE + m.content)
                    break
        else:
            msgs = messages

        p = super().payload(msgs, images, max_tokens)
        # Cerebras enforces strict schema validation: stream_options is not part
        # of ChatCompletionRequest (usage is streamed on the final chunk), and
        # max_completion_tokens is the primary token-limit field.
        p.pop("stream_options", None)
        budget = p.pop("max_tokens")
        if self.reasoning_effort:
            effort = self.reasoning_effort
        elif planner or _requires_reasoning(self.model):
            effort = "low"
        else:
            effort = "none"
        p["reasoning_effort"] = effort
        p["max_completion_tokens"] = budget if effort == "none" else budget + REASONING_HEADROOM
        if planner:
            p["tools"] = [TOOL_SPEC]
            p["tool_choice"] = {"type": "function", "function": {"name": TOOL_NAME}}
        return p

    async def stream(
        self,
        messages: list[Message],
        *,
        images: Sequence[Frame] = (),
        tools: Sequence[ToolSpec] = (),
        max_tokens: int = 800,
    ) -> AsyncIterator[str]:
        if not self.base_url:
            raise ProviderError("no base URL for cerebras")
        self.timing = StreamTiming()
        calls: dict[int, dict[str, str]] = {}
        async for ev in sse_json(
            f"{self.base_url}/chat/completions",
            headers=self.headers(),
            payload=self.payload(messages, images, max_tokens),
            timing=self.timing,
            base_url=self.base_url,
            model_spec=self.name,
        ):
            if "error" in ev:
                err = ev["error"]
                msg = err.get("message", "") if isinstance(err, dict) else str(err)
                raise ProviderError(f"cerebras error: {redact_provider_text(msg)[:200]}")
            for choice in ev.get("choices") or []:
                delta = choice.get("delta") or {}
                text = delta.get("content")
                if text:
                    self.timing.mark_token()
                    yield text
                for tc in delta.get("tool_calls") or []:
                    slot = calls.setdefault(int(tc.get("index", len(calls))), {"name": "", "arguments": ""})
                    fn = tc.get("function") or {}
                    slot["name"] += fn.get("name") or ""
                    slot["arguments"] += fn.get("arguments") or ""
                if choice.get("finish_reason") == "length":
                    self.timing.truncated = True
            usage = ev.get("usage")
            if usage:
                self.timing.input_tokens = usage.get("prompt_tokens")
                self.timing.output_tokens = usage.get("completion_tokens")
        for _, call in sorted(calls.items()):
            if call["name"] == TOOL_NAME:
                lines = _extract_command_lines(call["arguments"])
                if lines:
                    self.timing.mark_token()
                    yield "\n".join(lines) + "\n"
        self.timing.mark_done()


def create(model: str, config) -> CerebrasProvider:
    return CerebrasProvider(
        model,
        config.api_key("cerebras"),
        config.base_url("cerebras") or BASE_URL,
        reasoning_effort=config.reasoning_effort,
    )
