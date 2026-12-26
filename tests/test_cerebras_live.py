"""Unit tests for Cerebras Live backend (`cerebras-live:inkling-2-small`)."""

from __future__ import annotations

import asyncio
import json

import httpx
import pytest

from freefall.config import Config
from freefall.live import TOOLS, make_backend
from freefall.live.cerebras import _strip_old_images
from freefall.providers import _http
from freefall.types import Frame

FRAME = Frame(b"\xff\xd8jpeg", 1280, 800, 0.0)


def sse(events):
    body = "".join(f"data: {json.dumps(e)}\n\n" for e in events) + "data: [DONE]\n\n"
    return httpx.Response(200, content=body.encode(), headers={"content-type": "text/event-stream"})


class StubSTT:
    def __init__(self, reply: str):
        self.reply = reply
        self.calls = 0

    async def transcribe(self, pcm: bytes, rate: int) -> str:
        self.calls += 1
        return self.reply


def test_cerebras_live_requires_key(monkeypatch):
    monkeypatch.delenv("CEREBRAS_API_KEY", raising=False)
    b = make_backend("cerebras-live:inkling-2-small", Config())
    with pytest.raises(RuntimeError, match="CEREBRAS_API_KEY"):
        asyncio.run(b.connect("sys", TOOLS))


def test_cerebras_live_tool_call_and_follow_up_replay(monkeypatch):
    seen = []
    responses = [
        sse(
            [
                {"choices": [{"delta": {"role": "assistant", "reasoning": "Open Calculator."}}]},
                {
                    "choices": [
                        {
                            "delta": {
                                "tool_calls": [
                                    {
                                        "index": 0,
                                        "id": "call_1",
                                        "type": "function",
                                        "function": {
                                            "name": "act",
                                            "arguments": '{"lines": ["open \\"Calculator\\""]}',
                                        },
                                    }
                                ]
                            },
                            "finish_reason": "tool_calls",
                        }
                    ]
                },
                {"choices": [], "usage": {"prompt_tokens": 100, "completion_tokens": 20}},
            ]
        ),
        sse(
            [
                {"choices": [{"delta": {"role": "assistant", "content": "Opened Calculator."}}]},
                {"choices": [], "usage": {"prompt_tokens": 140, "completion_tokens": 8}},
            ]
        ),
    ]

    def handler(request):
        seen.append(json.loads(request.content))
        return responses.pop(0)

    c = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    monkeypatch.setattr(_http, "client", lambda base_url="": c)
    monkeypatch.setenv("CEREBRAS_API_KEY", "csk-test12345678")

    async def run():
        b = make_backend("cerebras-live:inkling-2-small", Config(), stt=StubSTT("open calculator"))
        await b.connect("You are Freefall live.", TOOLS)
        await b.send_frame(FRAME)
        await b.send_text("open calculator")
        events = []
        async for ev in b.events():
            events.append(ev)
            if ev.kind == "tool_call":
                await b.send_tool_result(ev.call_id, ev.name, {"ok": True})
            elif ev.kind == "turn_complete":
                await b.close()
        return events

    events = asyncio.run(run())
    kinds = [e.kind for e in events]
    assert "tool_call" in kinds and "transcript_out" in kinds and "turn_complete" in kinds
    tc = next(e for e in events if e.kind == "tool_call")
    assert tc.name == "act" and tc.args == {"lines": ['open "Calculator"']}
    out = next(e for e in events if e.kind == "transcript_out")
    assert out.text == "Opened Calculator."
    # First request includes image and tools, no stream_options.
    assert "stream_options" not in seen[0]
    assert seen[0]["model"] == "inkling-2-small"
    assert any(t["function"]["name"] == "act" for t in seen[0]["tools"])
    # Second request replays reasoning + tool_calls and matching tool result.
    assistant_msg = seen[1]["messages"][-2]
    tool_msg = seen[1]["messages"][-1]
    assert assistant_msg["reasoning"] == "Open Calculator."
    assert assistant_msg["tool_calls"][0]["id"] == "call_1"
    assert tool_msg["role"] == "tool" and tool_msg["tool_call_id"] == "call_1"


def test_strip_old_images_keeps_only_newest():
    msgs = [
        {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:a"}}, {"type": "text", "text": "one"}]},
        {"role": "assistant", "content": "ok"},
        {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:b"}}, {"type": "text", "text": "two"}]},
    ]
    cleaned = _strip_old_images(msgs)
    assert cleaned[0]["content"] == "one"
    assert isinstance(cleaned[2]["content"], list) and cleaned[2]["content"][0]["image_url"]["url"] == "data:b"


def test_deepgram_transcription(monkeypatch):
    from freefall.audio import stt as stt_mod
    from freefall.audio.stt import MissingSTTKey, make_stt

    seen = []

    def handler(request):
        seen.append(request)
        return httpx.Response(
            200,
            json={"results": {"channels": [{"alternatives": [{"transcript": "open calculator"}]}]}},
        )

    c = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    monkeypatch.setattr(stt_mod, "client", lambda base_url="": c)
    monkeypatch.delenv("DEEPGRAM_API_KEY", raising=False)
    stt_missing = make_stt("deepgram:nova-3", Config())
    assert stt_missing.key_missing
    with pytest.raises(MissingSTTKey):
        asyncio.run(stt_missing.transcribe(b"\x00\x00" * 1600, 16000))

    monkeypatch.setenv("DEEPGRAM_API_KEY", "dg-test-key-123456")
    stt = make_stt("deepgram:nova-3", Config())
    assert not stt.key_missing
    text = asyncio.run(stt.transcribe(b"\x00\x00" * 1600, 16000))
    assert text == "open calculator"
    req = seen[0]
    assert req.url.host == "api.deepgram.com" and req.url.path == "/v1/listen"
    assert req.url.params["model"] == "nova-3" and req.url.params["language"] == "multi"
    assert req.headers["authorization"] == "Token dg-test-key-123456"
    assert req.headers["content-type"] == "audio/wav"
    assert req.content.startswith(b"RIFF")

    # Flux spec maps to nova-3 for REST push-to-talk while Flux WS handles Live mode.
    stt_flux = make_stt("deepgram:flux-general-en", Config())
    assert asyncio.run(stt_flux.transcribe(b"\x00\x00" * 1600, 16000)) == "open calculator"
    assert seen[1].url.params["model"] == "nova-3" and seen[1].url.params["language"] == "en"

    # Retries once when Deepgram closes an idle keep-alive socket (RemoteProtocolError).
    attempts = 0

    def flaky_handler(request):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise httpx.RemoteProtocolError("Server disconnected without sending a response.")
        return httpx.Response(
            200,
            json={"results": {"channels": [{"alternatives": [{"transcript": "open safari"}]}]}},
        )

    c_flaky = httpx.AsyncClient(transport=httpx.MockTransport(flaky_handler))
    monkeypatch.setattr(stt_mod, "client", lambda base_url="": c_flaky)
    assert asyncio.run(stt_flux.transcribe(b"\x00\x00" * 1600, 16000)) == "open safari"
    assert attempts == 2


def test_flux_ws_url_and_streaming_turn(monkeypatch):
    from freefall.live import cerebras as cl

    monkeypatch.setenv("DEEPGRAM_API_KEY", "dg-flux-key-123456")
    monkeypatch.setenv("CEREBRAS_API_KEY", "csk-test12345678")

    url, key = cl._flux_ws_url(Config(stt="deepgram:flux-general-multi"), 16000)
    assert key == "dg-flux-key-123456"
    assert url.startswith("wss://api.deepgram.com/v2/listen?")
    assert "model=flux-general-multi" in url and "encoding=linear16" in url and "sample_rate=16000" in url

    url_en, _ = cl._flux_ws_url(Config(stt="deepgram:nova-3", stt_language="en"), 16000)
    assert "model=flux-general-en" in url_en

    assert cl._flux_ws_url(Config(stt="whisper:small"), 16000) is None

    # Simulate Deepgram Flux TurnInfo messages (cumulative partials -> delta emission -> EndOfTurn).
    class FakeFluxWS:
        def __init__(self):
            self.sent: list[bytes | str] = []
            self._closed = asyncio.Event()
            self._msgs = [
                json.dumps({"type": "TurnInfo", "event": "StartOfTurn", "transcript": "open"}),
                json.dumps({"type": "TurnInfo", "event": "Update", "transcript": "open calc"}),
                json.dumps({"type": "TurnInfo", "event": "Update", "transcript": "open calculator"}),
                json.dumps({"type": "TurnInfo", "event": "EndOfTurn", "transcript": "open calculator"}),
            ]

        async def send(self, data):
            self.sent.append(data)

        async def close(self):
            self._closed.set()

        def __aiter__(self):
            return self

        async def __anext__(self):
            if self._msgs:
                return self._msgs.pop(0)
            await self._closed.wait()
            raise StopAsyncIteration

    fake_ws = FakeFluxWS()

    async def fake_connect(url, **kw):
        assert kw["additional_headers"]["Authorization"] == "Token dg-flux-key-123456"
        return fake_ws

    c = httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda req: sse(
                [
                    {"choices": [{"delta": {"role": "assistant", "content": "Opened Calculator."}}]},
                    {"choices": [], "usage": {"prompt_tokens": 50, "completion_tokens": 5}},
                ]
            )
        )
    )
    monkeypatch.setattr(cl.websockets, "connect", fake_connect)
    monkeypatch.setattr(_http, "client", lambda base_url="": c)

    async def run():
        b = make_backend("cerebras-live:inkling-2-small", Config(stt="deepgram:flux-general-multi"))
        await b.connect("You are Freefall live.", TOOLS)
        await b.send_audio(b"\x01\x00" * 320, 16000)
        events = []
        async for ev in b.events():
            events.append(ev)
            if ev.kind == "turn_complete":
                await b.close()
        return events

    events = asyncio.run(run())
    partials = [e.text for e in events if e.kind == "transcript_in" and not e.final]
    finals = [e.text for e in events if e.kind == "transcript_in" and e.final]
    assert "".join(partials) == "open calculator"
    assert finals == ["open calculator"]
    assert any(e.kind == "activity" and e.active for e in events)
    assert any(e.kind == "activity" and not e.active for e in events)
    assert any(e.kind == "transcript_out" and e.text == "Opened Calculator." for e in events)
    assert any(isinstance(x, bytes) for x in fake_ws.sent)
    assert any(isinstance(x, str) and "CloseStream" in x for x in fake_ws.sent)
