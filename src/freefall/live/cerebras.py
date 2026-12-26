"""Cerebras Live backend: always-on voice + screen session powered by Inkling 2 Small.

Cerebras Inference serves `inkling-2-small` over Chat Completions (text + JPEG/PNG
images + multi-turn tool calls at ~1,500 tok/s), with no audio-input channel.
This backend implements `LiveBackend` by combining:
  - Deepgram Flux v2 real-time WebSocket (`wss://api.deepgram.com/v2/listen`,
    `flux-general-multi` / `flux-general-en`) when `DEEPGRAM_API_KEY` is set and
    Deepgram STT is configured — native ~100 ms end-of-turn detection, live
    interim transcripts, and reliable barge-in with zero per-turn handshake;
  - Fallback to local voice activity detection (`EnergyVAD`) + configured or
    on-device `local_speech` STT (`whisper:small` / `parakeet:v3`);
  - Streaming Chat Completions against `https://api.cerebras.ai/v1/chat/completions`
    with LiveAgent's tool specs (`act`, `find`, `check`, `say`, `draw`, `task`),
    replaying complete assistant messages (including `reasoning` and `tool_calls`)
    and attaching only the newest screenshot so every request stays within
    Cerebras's per-request image limit.
"""

from __future__ import annotations

import asyncio
import json
import re
import sys
from contextlib import suppress
from typing import Any, AsyncIterator, Sequence
from urllib.parse import urlencode

import websockets

from ..audio import local_speech
from ..audio.stt import make_stt
from ..audio.vad import EnergyVAD
from ..config import Config, split_spec, ws_proxy
from ..providers._http import sse_json
from ..providers.cerebras import BASE_URL, KEY_ENV, REASONING_HEADROOM
from ..redact import describe_error, redact_provider_text
from ..types import Frame, ToolSpec
from .base import LiveEvent, Usage, resample_pcm16

MAX_TOOL_ROUNDS = 6
MAX_HISTORY_MESSAGES = 16
LIVE_MAX_TOKENS = 600
_LOCAL_MODEL_ORDER = ("whisper:small", "parakeet:v3", "canary:180m-flash", "whisper:turbo")


def _tool_defs(tools: Sequence[ToolSpec]) -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {
                "name": t.name,
                "description": t.description,
                "parameters": t.parameters or {"type": "object", "properties": {}},
            },
        }
        for t in tools
    ]


def _strip_old_images(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep only the newest user image so requests never exceed Cerebras's
    per-request image cap (2 images on Free Trial, 10 on Pay as You Go)."""
    out: list[dict[str, Any]] = []
    last_img_idx = -1
    for i, msg in enumerate(messages):
        content = msg.get("content")
        if isinstance(content, list) and any(isinstance(p, dict) and p.get("type") == "image_url" for p in content):
            last_img_idx = i
    for i, msg in enumerate(messages):
        content = msg.get("content")
        if i != last_img_idx and isinstance(content, list):
            texts = [p.get("text", "") for p in content if isinstance(p, dict) and p.get("type") == "text"]
            joined = "\n".join(t for t in texts if t).strip() or "[earlier screenshot]"
            msg = {**msg, "content": joined}
        out.append(msg)
    return out


def _trim_history(history: list[dict[str, Any]], limit: int = MAX_HISTORY_MESSAGES) -> list[dict[str, Any]]:
    """Keep the tail of conversation history starting on a user message so no
    tool result is ever orphaned from its assistant tool_calls."""
    if len(history) <= limit:
        return history
    tail = history[-limit:]
    for i, msg in enumerate(tail):
        if msg.get("role") == "user":
            return tail[i:]
    return []


def _parse_args(raw: str) -> dict[str, Any]:
    try:
        parsed = json.loads(raw) if raw.strip() else {}
    except json.JSONDecodeError:
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _flux_ws_url(config: Config, rate: int) -> tuple[str, str] | None:
    """Return `(ws_url, api_key)` for Deepgram Flux v2 streaming when Deepgram
    STT is configured with a key, else None."""
    vendor, model = split_spec(config.stt or "")
    if vendor != "deepgram":
        return None
    key = config.api_key("deepgram")
    if not key:
        return None
    base = (config.base_url("deepgram") or "https://api.deepgram.com").rstrip("/")
    ws_base = re.sub(r"^http", "ws", base, count=1)
    if model.startswith("flux"):
        flux_model = model
    elif (config.stt_language or "").strip().lower().startswith("en"):
        flux_model = "flux-general-en"
    else:
        flux_model = "flux-general-multi"
    params = urlencode(
        {
            "model": flux_model,
            "encoding": "linear16",
            "sample_rate": str(rate),
            "eot_threshold": "0.7",
            "eot_timeout_ms": "1800",
        }
    )
    return f"{ws_base}/v2/listen?{params}", key


def _resolve_stt(config: Config):
    """Find a working batch STT backend for Cerebras Live: configured STT when
    usable, else any on-device speech model already installed on this computer."""
    spec = (config.stt or "").strip()
    if spec and spec.lower() not in ("off", "none"):
        try:
            if local_speech.is_local(spec):
                if local_speech.installed(spec):
                    return make_stt(spec, config)
            else:
                from ..cli import _vendor_has_key

                if _vendor_has_key(config, spec):
                    return make_stt(spec, config)
        except Exception:
            pass
    for model_id in _LOCAL_MODEL_ORDER:
        if local_speech.installed(model_id):
            try:
                return local_speech.make(model_id, language=config.stt_language)
            except Exception:
                continue
    return None


class CerebrasLiveBackend:
    max_fps = 1.0
    burst_fps = 1.5
    audio_rate = 16_000
    prefers_crops = False

    def __init__(
        self,
        model: str,
        api_key: str | None,
        base_url: str,
        config: Config,
        *,
        silence_ms: int = 300,
        speak: bool = False,
        stt: Any = None,
    ):
        self.model = model or "inkling-2-small"
        self.name = f"cerebras-live:{self.model}"
        self._key = api_key
        self.base_url = base_url.rstrip("/")
        self._config = config
        self._speak = speak
        self._reasoning_effort = (config.reasoning_effort or "").strip()
        self._stt = stt
        self._stt_injected = stt is not None
        self._vad = EnergyVAD(rate=self.audio_rate, hangover_ms=max(450, silence_ms))
        self._system = ""
        self._tools: list[dict[str, Any]] = []
        self._history: list[dict[str, Any]] = []
        self._latest_frame: Frame | None = None
        self._latest_note = ""
        self._q: asyncio.Queue[LiveEvent] = asyncio.Queue()
        self._turn_task: asyncio.Task | None = None
        self._stt_task: asyncio.Task | None = None
        self._flux_ws: Any = None
        self._flux_reader: asyncio.Task | None = None
        self._pending_tools: dict[str, dict[str, Any] | None] = {}
        self._tools_ready: asyncio.Event | None = None
        self._closed = False
        self._warned_no_stt = False
        self._call_seq = 0

    async def connect(self, system: str, tools: Sequence[ToolSpec]) -> None:
        if not self._key:
            raise RuntimeError(f"no Cerebras API key (set {KEY_ENV})")
        if not self.base_url:
            raise RuntimeError("no base URL for cerebras")
        self._system = system
        self._tools = _tool_defs(tools)
        if not self._stt_injected:
            await self._connect_flux()
        if self._stt is None:
            self._stt = _resolve_stt(self._config)

    async def _connect_flux(self) -> None:
        target = _flux_ws_url(self._config, self.audio_rate)
        if target is None:
            return
        url, key = target
        try:
            ws = await websockets.connect(
                url,
                additional_headers={"Authorization": f"Token {key}"},
                open_timeout=8.0,
                ping_interval=15.0,
                ping_timeout=15.0,
                proxy=ws_proxy(url),
            )
            self._flux_ws = ws
            self._flux_reader = asyncio.create_task(self._read_flux(ws))
        except Exception as exc:
            print(
                f"Cerebras Live: Deepgram Flux WS unavailable ({describe_error(exc, 120)}); using fallback STT",
                file=sys.stderr,
                flush=True,
            )
            self._flux_ws = None

    async def _read_flux(self, ws: Any) -> None:
        active = False
        sent_prefix = ""
        try:
            async for raw in ws:
                if self._closed:
                    return
                if not isinstance(raw, str):
                    continue
                try:
                    msg = json.loads(raw)
                except ValueError:
                    continue
                if msg.get("type") != "TurnInfo":
                    continue
                event = msg.get("event")
                transcript = str(msg.get("transcript") or "").strip()
                if event == "StartOfTurn":
                    if not active:
                        active = True
                        sent_prefix = ""
                        await self._cancel_turn(interrupted=True)
                        await self._q.put(LiveEvent("activity", active=True))
                    if transcript and transcript.startswith(sent_prefix) and len(transcript) > len(sent_prefix):
                        delta = transcript[len(sent_prefix) :]
                        sent_prefix = transcript
                        await self._q.put(LiveEvent("transcript_in", text=delta, final=False))
                elif event == "Update" and active and transcript:
                    if transcript.startswith(sent_prefix) and len(transcript) > len(sent_prefix):
                        delta = transcript[len(sent_prefix) :]
                        sent_prefix = transcript
                        await self._q.put(LiveEvent("transcript_in", text=delta, final=False))
                elif event == "EndOfTurn":
                    sent_prefix = ""
                    if active:
                        active = False
                        await self._q.put(LiveEvent("activity", active=False))
                    if transcript and re.search(r"[A-Za-z0-9\u00C0-\u024F\u0400-\u9FFF]", transcript):
                        await self._q.put(LiveEvent("transcript_in", text=transcript, final=True))
                        await self.send_text(transcript)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            if not self._closed:
                print(
                    f"Cerebras Live: Deepgram Flux stream ended ({describe_error(exc, 120)}); falling back to batch STT",
                    file=sys.stderr,
                    flush=True,
                )
        finally:
            if self._flux_ws is ws:
                self._flux_ws = None
            if active and not self._closed:
                await self._q.put(LiveEvent("activity", active=False))

    def _headers(self) -> dict[str, str]:
        return {
            "content-type": "application/json",
            "authorization": f"Bearer {self._key}",
        }

    async def send_frame(self, frame: Frame, note: str = "") -> bool:
        self._latest_frame = frame
        if note:
            self._latest_note = note
        return True

    async def send_audio(self, pcm: bytes, rate: int) -> None:
        if self._closed or not pcm:
            return
        if rate != self.audio_rate:
            pcm = resample_pcm16(pcm, rate, self.audio_rate)
        ws = self._flux_ws
        if ws is not None:
            try:
                await ws.send(pcm)
                return
            except Exception:
                self._flux_ws = None
        for ev in self._vad.feed(pcm, emit_speech=False):
            if ev.kind == "start":
                await self._cancel_turn(interrupted=True)
                await self._q.put(LiveEvent("activity", active=True))
            elif ev.kind == "end":
                await self._q.put(LiveEvent("activity", active=False))
                if ev.pcm:
                    self._start_transcription(ev.pcm)

    def _start_transcription(self, pcm: bytes) -> None:
        if self._stt_task is not None and not self._stt_task.done():
            self._stt_task.cancel()
        self._stt_task = asyncio.create_task(self._transcribe_and_turn(pcm))

    async def _transcribe_and_turn(self, pcm: bytes) -> None:
        if self._stt is None:
            self._stt = _resolve_stt(self._config)
        if self._stt is None:
            if not self._warned_no_stt:
                self._warned_no_stt = True
                await self._q.put(
                    LiveEvent(
                        "transcript_out",
                        text="Install a speech model in Settings > Voice (e.g. Whisper Small) to talk in Cerebras Live.",
                        final=True,
                    )
                )
                await self._q.put(LiveEvent("turn_complete"))
            return
        try:
            text = (await self._stt.transcribe(pcm, self.audio_rate)).strip()
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            await self._q.put(LiveEvent("transcript_failed"))
            await self._q.put(LiveEvent("error", text=f"speech transcription failed: {describe_error(exc, 160)}"))
            return
        # Ignore empty noise or hallucinated punctuation-only transcripts.
        if not text or not re.search(r"[A-Za-z0-9\u00C0-\u024F\u0400-\u9FFF]", text):
            await self._q.put(LiveEvent("transcript_in", text="", final=True))
            return
        await self._q.put(LiveEvent("transcript_in", text=text, final=True))
        await self.send_text(text)

    async def send_text(self, text: str) -> None:
        if self._closed or not text.strip():
            return
        await self._cancel_turn(interrupted=False)
        self._turn_task = asyncio.create_task(self._run_turn(text.strip()))

    async def send_tool_result(self, call_id: str, name: str, result: dict) -> None:
        if call_id not in self._pending_tools:
            return
        self._pending_tools[call_id] = result
        if self._tools_ready is not None and all(v is not None for v in self._pending_tools.values()):
            self._tools_ready.set()

    async def _cancel_turn(self, *, interrupted: bool) -> None:
        task = self._turn_task
        self._turn_task = None
        if task is not None and not task.done():
            task.cancel()
            with suppress(asyncio.CancelledError, Exception):
                await task
            if interrupted:
                await self._q.put(LiveEvent("interrupted"))
        self._pending_tools.clear()
        self._tools_ready = None

    def _user_message(self, text: str) -> dict[str, Any]:
        frame = self._latest_frame
        if frame is None:
            return {"role": "user", "content": text}
        note = f" ({self._latest_note})" if self._latest_note else ""
        self._latest_note = ""
        return {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": frame.data_url()}},
                {"type": "text", "text": f"Current screen ({frame.width}x{frame.height}){note}.\nUser: {text}"},
            ],
        }

    def _payload(self) -> dict[str, Any]:
        messages: list[dict[str, Any]] = []
        if self._system:
            messages.append({"role": "system", "content": self._system})
        messages.extend(_strip_old_images(_trim_history(self._history)))
        effort = self._reasoning_effort or "low"
        budget = LIVE_MAX_TOKENS if effort == "none" else LIVE_MAX_TOKENS + REASONING_HEADROOM
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": True,
            "temperature": 0.2,
            "reasoning_effort": effort,
            "max_completion_tokens": budget,
        }
        if self._tools:
            payload["tools"] = self._tools
            payload["tool_choice"] = "auto"
        return payload

    async def _stream_once(self) -> tuple[str, str, list[dict[str, Any]]]:
        content_parts: list[str] = []
        reasoning_parts: list[str] = []
        calls: dict[int, dict[str, str]] = {}
        async for ev in sse_json(
            f"{self.base_url}/chat/completions",
            headers=self._headers(),
            payload=self._payload(),
            base_url=self.base_url,
            model_spec=self.name,
        ):
            if "error" in ev:
                err = ev["error"]
                msg = err.get("message", "") if isinstance(err, dict) else str(err)
                raise RuntimeError(f"cerebras-live error: {redact_provider_text(msg)[:200]}")
            for ch in ev.get("choices") or []:
                delta = ch.get("delta") or {}
                if delta.get("reasoning"):
                    reasoning_parts.append(delta["reasoning"])
                if delta.get("content"):
                    content_parts.append(delta["content"])
                for tc in delta.get("tool_calls") or []:
                    idx = int(tc.get("index", len(calls)))
                    slot = calls.setdefault(idx, {"id": "", "name": "", "arguments": ""})
                    if tc.get("id"):
                        slot["id"] = tc["id"]
                    fn = tc.get("function") or {}
                    slot["name"] += fn.get("name") or ""
                    slot["arguments"] += fn.get("arguments") or ""
            usage = ev.get("usage")
            if usage:
                await self._q.put(
                    LiveEvent(
                        "usage",
                        usage=Usage(
                            in_text=int(usage.get("prompt_tokens") or 0),
                            out_text=int(usage.get("completion_tokens") or 0),
                        ),
                    )
                )
        ordered_calls: list[dict[str, Any]] = []
        for _, call in sorted(calls.items()):
            if not call["name"]:
                continue
            cid = call["id"]
            if not cid:
                self._call_seq += 1
                cid = f"cerebras_call_{self._call_seq}"
            ordered_calls.append(
                {
                    "id": cid,
                    "type": "function",
                    "function": {"name": call["name"], "arguments": call["arguments"]},
                }
            )
        return "".join(content_parts), "".join(reasoning_parts), ordered_calls

    async def _run_turn(self, user_text: str) -> None:
        self._history.append(self._user_message(user_text))
        self._history = _trim_history(self._history)
        try:
            for _ in range(MAX_TOOL_ROUNDS):
                content, reasoning, tool_calls = await self._stream_once()
                assistant_msg: dict[str, Any] = {"role": "assistant", "content": content or ""}
                if reasoning:
                    assistant_msg["reasoning"] = reasoning
                if tool_calls:
                    assistant_msg["tool_calls"] = tool_calls
                self._history.append(assistant_msg)
                if not tool_calls:
                    reply = content.strip()
                    if reply:
                        await self._q.put(LiveEvent("transcript_out", text=reply, final=True))
                    await self._q.put(LiveEvent("turn_complete"))
                    return
                # Dispatch every tool call to LiveAgent and wait for its results.
                self._pending_tools = {tc["id"]: None for tc in tool_calls}
                self._tools_ready = asyncio.Event()
                for tc in tool_calls:
                    await self._q.put(
                        LiveEvent(
                            "tool_call",
                            call_id=tc["id"],
                            name=tc["function"]["name"],
                            args=_parse_args(tc["function"]["arguments"]),
                        )
                    )
                try:
                    async with asyncio.timeout(30.0):
                        await self._tools_ready.wait()
                except TimeoutError:
                    for cid, res in list(self._pending_tools.items()):
                        if res is None:
                            self._pending_tools[cid] = {"ok": False, "error": "tool timed out"}
                for tc in tool_calls:
                    cid = tc["id"]
                    res = self._pending_tools.get(cid) or {"ok": False, "error": "no result"}
                    self._history.append(
                        {
                            "role": "tool",
                            "tool_call_id": cid,
                            "content": json.dumps(res, ensure_ascii=False),
                        }
                    )
                self._pending_tools.clear()
                self._tools_ready = None
            await self._q.put(LiveEvent("turn_complete"))
        except asyncio.CancelledError:
            if self._history and self._history[-1].get("role") == "assistant" and self._history[-1].get("tool_calls"):
                for tc in self._history[-1]["tool_calls"]:
                    cid = tc["id"]
                    res = self._pending_tools.get(cid) or {"ok": False, "error": "interrupted by user"}
                    self._history.append(
                        {
                            "role": "tool",
                            "tool_call_id": cid,
                            "content": json.dumps(res, ensure_ascii=False),
                        }
                    )
            raise
        except Exception as exc:
            msg = describe_error(exc, 200)
            print(f"Cerebras Live error: {msg}", file=sys.stderr, flush=True)
            await self._q.put(LiveEvent("error", text=msg))
            await self._q.put(LiveEvent("turn_complete"))

    async def events(self) -> AsyncIterator[LiveEvent]:
        while True:
            ev = await self._q.get()
            yield ev
            if ev.kind == "closed":
                return

    async def close(self) -> None:
        self._closed = True
        ws, self._flux_ws = self._flux_ws, None
        if ws is not None:
            with suppress(Exception):
                await ws.send(json.dumps({"type": "CloseStream"}))
            with suppress(Exception):
                await ws.close()
        if self._flux_reader is not None and not self._flux_reader.done():
            self._flux_reader.cancel()
        if self._stt_task is not None and not self._stt_task.done():
            self._stt_task.cancel()
        await self._cancel_turn(interrupted=False)
        await self._q.put(LiveEvent("closed"))


def create(model: str, config: Config, silence_ms: int = 300, speak: bool = False, **kw) -> CerebrasLiveBackend:
    return CerebrasLiveBackend(
        model or "inkling-2-small",
        config.api_key("cerebras"),
        config.base_url("cerebras") or BASE_URL,
        config,
        silence_ms=silence_ms,
        speak=speak,
        **kw,
    )
