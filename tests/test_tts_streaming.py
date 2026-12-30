"""Tests for xAI WebSocket streaming TTS + HA async_stream_tts_audio."""

from __future__ import annotations

import asyncio
import base64
import json
from collections.abc import AsyncGenerator
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from aiohttp import ClientSession, WSMsgType, web
from homeassistant.components.tts import ATTR_VOICE
from homeassistant.exceptions import HomeAssistantError

from custom_components.grok_conversation import tts as tts_mod
from custom_components.grok_conversation import voice_api as voice_api_mod
from custom_components.grok_conversation.voice_api import (
    XAIVoiceError,
    async_tts_stream,
)
from custom_components.grok_conversation.voice_const import XAI_TTS_WS_URL


class _FakeWSMessage:
    def __init__(self, msg_type: WSMsgType, data: Any = None) -> None:
        self.type = msg_type
        self.data = data


class _FakeWS:
    """Minimal aiohttp ClientWebSocketResponse stand-in (concurrent-safe)."""

    def __init__(self, inbound: list[_FakeWSMessage] | None = None) -> None:
        self._inbound: asyncio.Queue[_FakeWSMessage | None] = asyncio.Queue()
        for item in inbound or []:
            self._inbound.put_nowait(item)
        self.sent: list[Any] = []
        self.closed = False
        self._close_emitted = False

    def push(self, message: _FakeWSMessage) -> None:
        self._inbound.put_nowait(message)

    async def send_json(self, data: Any) -> None:
        if self.closed:
            raise ConnectionError("websocket closed")
        self.sent.append(data)

    async def close(self) -> None:
        self.closed = True
        # Wake a blocked receiver.
        self._inbound.put_nowait(None)

    def __aiter__(self):
        return self

    async def __anext__(self) -> _FakeWSMessage:
        while True:
            item = await self._inbound.get()
            if item is not None:
                return item
            if self.closed and not self._close_emitted:
                self._close_emitted = True
                return _FakeWSMessage(WSMsgType.CLOSED)
            if self.closed:
                raise StopAsyncIteration
            # Spurious wake with no message — keep waiting.

    def exception(self) -> Exception | None:
        return RuntimeError("ws boom")


class _FakeWSContext:
    def __init__(self, ws: _FakeWS) -> None:
        self._ws = ws

    def __await__(self):
        # Support asyncio.wait_for(ws_cm.__aenter__()) used by async_tts_stream.
        return self.__aenter__().__await__()

    async def __aenter__(self) -> _FakeWS:
        return self._ws

    async def __aexit__(self, *args: Any) -> None:
        await self._ws.close()


async def _agen(*parts: str) -> AsyncGenerator[str]:
    for part in parts:
        yield part


def _audio_msg(data: bytes) -> _FakeWSMessage:
    return _FakeWSMessage(
        WSMsgType.TEXT,
        json.dumps(
            {"type": "audio.delta", "delta": base64.b64encode(data).decode()}
        ),
    )


def _done_msg() -> _FakeWSMessage:
    return _FakeWSMessage(
        WSMsgType.TEXT, json.dumps({"type": "audio.done", "trace_id": "t1"})
    )


@pytest.mark.asyncio
async def test_async_tts_stream_yields_audio_deltas() -> None:
    """WebSocket text.delta/text.done → audio.delta bytes then audio.done."""
    audio_a = b"ID3fake-a"
    audio_b = b"more-mp3"
    ws = _FakeWS()
    original_send = ws.send_json

    async def send_then_audio(data: Any) -> None:
        await original_send(data)
        # Emit audio only after text.done so the sender finishes first.
        if data.get("type") == "text.done":
            ws.push(_audio_msg(audio_a))
            ws.push(_audio_msg(audio_b))
            ws.push(_done_msg())

    ws.send_json = send_then_audio  # type: ignore[method-assign]
    session = MagicMock()
    session.ws_connect = MagicMock(return_value=_FakeWSContext(ws))

    chunks = [
        chunk
        async for chunk in async_tts_stream(
            session,
            "key",
            text_parts=_agen("Hello ", "world."),
            voice_id="eve",
            language="en",
            speed=1.0,
        )
    ]

    assert chunks == [audio_a, audio_b]
    assert ws.sent[0]["type"] == "text.delta"
    assert ws.sent[0]["delta"] == "Hello "
    assert ws.sent[1]["type"] == "text.delta"
    assert ws.sent[1]["delta"] == "world."
    assert ws.sent[2] == {"type": "text.done"}

    call_kwargs = session.ws_connect.call_args
    url = call_kwargs.args[0] if call_kwargs.args else call_kwargs.kwargs.get("url")
    assert url.startswith(XAI_TTS_WS_URL)
    assert "voice=eve" in url
    assert "language=en" in url
    assert "codec=mp3" in url
    timeout = call_kwargs.kwargs.get("timeout")
    assert timeout is voice_api_mod._TIMEOUT_TTS_WS
    assert timeout.ws_receive == 30.0


@pytest.mark.asyncio
async def test_async_tts_stream_empty_text_raises() -> None:
    """Empty message parts raise before text.done."""
    session = MagicMock()
    session.ws_connect = MagicMock(return_value=_FakeWSContext(_FakeWS()))
    with pytest.raises(XAIVoiceError, match="Empty TTS text"):
        async for _ in async_tts_stream(
            session, "key", text_parts=_agen("", ""), voice_id="eve"
        ):
            pass


@pytest.mark.asyncio
async def test_async_tts_stream_server_error_raises() -> None:
    """Server error event becomes XAIVoiceError."""
    inbound = [
        _FakeWSMessage(
            WSMsgType.TEXT,
            json.dumps({"type": "error", "message": "bad voice"}),
        )
    ]
    session = MagicMock()
    session.ws_connect = MagicMock(return_value=_FakeWSContext(_FakeWS(inbound)))
    with pytest.raises(XAIVoiceError, match="bad voice"):
        async for _ in async_tts_stream(
            session, "key", text_parts=_agen("Hi"), voice_id="eve"
        ):
            pass


@pytest.mark.asyncio
async def test_async_tts_stream_audio_before_text_done() -> None:
    """Audio deltas are yielded while the sender is still draining input."""
    gate = asyncio.Event()
    audio = b"early-mp3"

    async def slow_parts() -> AsyncGenerator[str]:
        yield "Hello "
        await gate.wait()
        yield "world."

    ws = _FakeWS()
    # Respond to the first delta before text.done is possible.
    original_send = ws.send_json

    async def send_and_push(data: Any) -> None:
        await original_send(data)
        if data.get("type") == "text.delta" and len(ws.sent) == 1:
            ws.push(_audio_msg(audio))
            ws.push(_done_msg())
            gate.set()

    ws.send_json = send_and_push  # type: ignore[method-assign]
    session = MagicMock()
    session.ws_connect = MagicMock(return_value=_FakeWSContext(ws))

    chunks = [
        chunk
        async for chunk in async_tts_stream(
            session, "key", text_parts=slow_parts(), voice_id="eve"
        )
    ]
    assert chunks == [audio]
    assert any(item.get("type") == "text.done" for item in ws.sent)


@pytest.mark.asyncio
async def test_async_tts_stream_closed_before_audio_done() -> None:
    """Socket CLOSED before audio.done raises (no audio yet)."""
    ws = _FakeWS([_FakeWSMessage(WSMsgType.CLOSED)])
    session = MagicMock()
    session.ws_connect = MagicMock(return_value=_FakeWSContext(ws))
    with pytest.raises(XAIVoiceError, match="closed before audio.done"):
        async for _ in async_tts_stream(
            session, "key", text_parts=_agen("Hi"), voice_id="eve"
        ):
            pass


@pytest.mark.asyncio
async def test_async_tts_stream_no_audio_on_done_raises() -> None:
    """audio.done with no audio.delta is an error (entity falls back to POST)."""
    ws = _FakeWS([_done_msg()])
    session = MagicMock()
    session.ws_connect = MagicMock(return_value=_FakeWSContext(ws))
    with pytest.raises(XAIVoiceError, match="no audio"):
        async for _ in async_tts_stream(
            session, "key", text_parts=_agen("Hi"), voice_id="eve"
        ):
            pass


@pytest.mark.asyncio
async def test_async_tts_stream_generator_close_cancels_sender(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cancelling the consumer cancels the sender task and closes the socket."""
    started = asyncio.Event()
    sender_tasks: list[asyncio.Task[Any]] = []
    real_create_task = asyncio.create_task

    def track_create_task(coro: Any, *args: Any, **kwargs: Any) -> asyncio.Task[Any]:
        task = real_create_task(coro, *args, **kwargs)
        sender_tasks.append(task)
        return task

    monkeypatch.setattr(voice_api_mod.asyncio, "create_task", track_create_task)

    async def blocked_parts() -> AsyncGenerator[str]:
        started.set()
        yield "Hello"
        await asyncio.Event().wait()  # block until the sender task is cancelled
        yield "never"

    ws = _FakeWS()
    session = MagicMock()
    session.ws_connect = MagicMock(return_value=_FakeWSContext(ws))

    agen = async_tts_stream(
        session, "key", text_parts=blocked_parts(), voice_id="eve"
    )
    # Same-task cancel via wait_for: cancels the async-gen body (and finally).
    with pytest.raises(TimeoutError):
        await asyncio.wait_for(agen.__anext__(), timeout=0.2)
    await agen.aclose()
    assert ws.closed
    assert sender_tasks
    assert all(task.cancelled() or task.done() for task in sender_tasks)


@pytest.mark.asyncio
async def test_async_tts_stream_real_aiohttp_websocket(
    socket_enabled: None,
) -> None:
    """End-to-end against a real aiohttp WebSocket server (covers WS timeout type)."""

    async def handler(request: web.Request) -> web.WebSocketResponse:
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        assert request.query.get("voice") == "eve"
        assert request.query.get("codec") == "mp3"
        got_done = False
        async for msg in ws:
            if msg.type != WSMsgType.TEXT:
                continue
            event = json.loads(msg.data)
            if event.get("type") == "text.delta":
                await ws.send_json(
                    {
                        "type": "audio.delta",
                        "delta": base64.b64encode(b"live-mp3").decode(),
                    }
                )
            elif event.get("type") == "text.done":
                got_done = True
                await ws.send_json({"type": "audio.done", "trace_id": "live"})
                break
        assert got_done
        await ws.close()
        return ws

    app = web.Application()
    app.router.add_get("/v1/tts", handler)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    try:
        sockets = site._server.sockets  # noqa: SLF001
        assert sockets
        port = sockets[0].getsockname()[1]
        url = f"ws://127.0.0.1:{port}/v1/tts"

        async with ClientSession() as session:
            old_url = voice_api_mod.XAI_TTS_WS_URL
            voice_api_mod.XAI_TTS_WS_URL = url
            try:
                chunks = [
                    chunk
                    async for chunk in async_tts_stream(
                        session,
                        "key",
                        text_parts=_agen("Hello live."),
                        voice_id="eve",
                        language="en",
                    )
                ]
            finally:
                voice_api_mod.XAI_TTS_WS_URL = old_url
        assert chunks == [b"live-mp3"]
    finally:
        await runner.cleanup()


@pytest.mark.asyncio
async def test_entity_stream_uses_websocket(
    hass: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """async_stream_tts_audio yields WebSocket chunks when the API is available."""
    if tts_mod._TTSAudioRequest is None or tts_mod._TTSAudioResponse is None:
        pytest.skip("HA build lacks TTSAudioRequest/TTSAudioResponse")

    entry = MagicMock()
    entry.entry_id = "test-entry"
    entry.title = "Grok"
    entry.data = {"api_key": "k"}
    entry.options = {}

    entity = tts_mod.XAIGrokTTSEntity(entry, {"eve": "Eve"})
    entity.hass = hass

    async def fake_stream(*args: Any, **kwargs: Any) -> AsyncGenerator[bytes]:
        yield b"chunk-1"
        yield b"chunk-2"

    monkeypatch.setattr(tts_mod, "async_tts_stream", fake_stream)
    monkeypatch.setattr(
        tts_mod, "async_get_clientsession", lambda _hass: MagicMock()
    )

    async def message_gen() -> AsyncGenerator[str]:
        yield "Hello from Assist."

    request = tts_mod._TTSAudioRequest("en", {ATTR_VOICE: "eve"}, message_gen())
    response = await entity.async_stream_tts_audio(request)
    assert response.extension == "mp3"
    assert [c async for c in response.data_gen] == [b"chunk-1", b"chunk-2"]


@pytest.mark.asyncio
async def test_entity_stream_falls_back_to_post(
    hass: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """WebSocket failure before audio falls back to unary POST."""
    if tts_mod._TTSAudioRequest is None or tts_mod._TTSAudioResponse is None:
        pytest.skip("HA build lacks TTSAudioRequest/TTSAudioResponse")

    entry = MagicMock()
    entry.entry_id = "test-entry"
    entry.title = "Grok"
    entry.data = {"api_key": "k"}
    entry.options = {}

    entity = tts_mod.XAIGrokTTSEntity(entry, {"eve": "Eve"})
    entity.hass = hass

    async def boom_stream(*args: Any, **kwargs: Any) -> AsyncGenerator[bytes]:
        # Consume the tee so buffered text is available for fallback.
        text_parts = kwargs.get("text_parts")
        if text_parts is not None:
            async for _ in text_parts:
                pass
        raise XAIVoiceError("ws down")
        yield b""  # pragma: no cover — make this an async generator

    monkeypatch.setattr(tts_mod, "async_tts_stream", boom_stream)
    monkeypatch.setattr(
        tts_mod, "async_get_clientsession", lambda _hass: MagicMock()
    )
    monkeypatch.setattr(
        tts_mod, "async_tts", AsyncMock(return_value=b"post-mp3")
    )

    async def message_gen() -> AsyncGenerator[str]:
        yield "Fallback please."

    request = tts_mod._TTSAudioRequest("en", {ATTR_VOICE: "eve"}, message_gen())
    response = await entity.async_stream_tts_audio(request)
    assert [c async for c in response.data_gen] == [b"post-mp3"]
    tts_mod.async_tts.assert_awaited_once()
    assert tts_mod.async_tts.await_args.kwargs["text"] == "Fallback please."


@pytest.mark.asyncio
async def test_entity_stream_empty_audio_falls_back_to_post(
    hass: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Stream that completes with no chunks falls back to POST."""
    if tts_mod._TTSAudioRequest is None or tts_mod._TTSAudioResponse is None:
        pytest.skip("HA build lacks TTSAudioRequest/TTSAudioResponse")

    entry = MagicMock()
    entry.entry_id = "test-entry"
    entry.title = "Grok"
    entry.data = {"api_key": "k"}
    entry.options = {}

    entity = tts_mod.XAIGrokTTSEntity(entry, {"eve": "Eve"})
    entity.hass = hass

    async def empty_stream(*args: Any, **kwargs: Any) -> AsyncGenerator[bytes]:
        text_parts = kwargs.get("text_parts")
        if text_parts is not None:
            async for _ in text_parts:
                pass
        if False:  # pragma: no cover
            yield b""

    monkeypatch.setattr(tts_mod, "async_tts_stream", empty_stream)
    monkeypatch.setattr(
        tts_mod, "async_get_clientsession", lambda _hass: MagicMock()
    )
    monkeypatch.setattr(
        tts_mod, "async_tts", AsyncMock(return_value=b"post-after-empty")
    )

    async def message_gen() -> AsyncGenerator[str]:
        yield "Say something."

    request = tts_mod._TTSAudioRequest("en", {ATTR_VOICE: "eve"}, message_gen())
    response = await entity.async_stream_tts_audio(request)
    assert [c async for c in response.data_gen] == [b"post-after-empty"]


@pytest.mark.asyncio
async def test_entity_stream_close_before_audio_falls_back(
    hass: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Socket closed before any audio → POST fallback."""
    if tts_mod._TTSAudioRequest is None or tts_mod._TTSAudioResponse is None:
        pytest.skip("HA build lacks TTSAudioRequest/TTSAudioResponse")

    entry = MagicMock()
    entry.entry_id = "test-entry"
    entry.title = "Grok"
    entry.data = {"api_key": "k"}
    entry.options = {}

    entity = tts_mod.XAIGrokTTSEntity(entry, {"eve": "Eve"})
    entity.hass = hass

    async def closed_stream(*args: Any, **kwargs: Any) -> AsyncGenerator[bytes]:
        text_parts = kwargs.get("text_parts")
        if text_parts is not None:
            async for _ in text_parts:
                pass
        raise XAIVoiceError("xAI TTS WebSocket closed before audio.done")
        yield b""  # pragma: no cover

    monkeypatch.setattr(tts_mod, "async_tts_stream", closed_stream)
    monkeypatch.setattr(
        tts_mod, "async_get_clientsession", lambda _hass: MagicMock()
    )
    monkeypatch.setattr(
        tts_mod, "async_tts", AsyncMock(return_value=b"post-closed")
    )

    async def message_gen() -> AsyncGenerator[str]:
        yield "Hi"

    request = tts_mod._TTSAudioRequest("en", {ATTR_VOICE: "eve"}, message_gen())
    response = await entity.async_stream_tts_audio(request)
    assert [c async for c in response.data_gen] == [b"post-closed"]


@pytest.mark.asyncio
async def test_entity_stream_midstream_failure_raises(
    hass: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Failure after audio has started does not silently fall back."""
    if tts_mod._TTSAudioRequest is None or tts_mod._TTSAudioResponse is None:
        pytest.skip("HA build lacks TTSAudioRequest/TTSAudioResponse")

    entry = MagicMock()
    entry.entry_id = "test-entry"
    entry.title = "Grok"
    entry.data = {"api_key": "k"}
    entry.options = {}

    entity = tts_mod.XAIGrokTTSEntity(entry, {"eve": "Eve"})
    entity.hass = hass

    async def partial_stream(*args: Any, **kwargs: Any) -> AsyncGenerator[bytes]:
        yield b"partial"
        raise XAIVoiceError("cut off")

    monkeypatch.setattr(tts_mod, "async_tts_stream", partial_stream)
    monkeypatch.setattr(
        tts_mod, "async_get_clientsession", lambda _hass: MagicMock()
    )
    post = AsyncMock(return_value=b"should-not-run")
    monkeypatch.setattr(tts_mod, "async_tts", post)

    async def message_gen() -> AsyncGenerator[str]:
        yield "Hello."

    request = tts_mod._TTSAudioRequest("en", {ATTR_VOICE: "eve"}, message_gen())
    response = await entity.async_stream_tts_audio(request)
    with pytest.raises(
        HomeAssistantError,
        match="xAI streaming TTS failed after audio started: XAIVoiceError",
    ) as excinfo:
        async for _ in response.data_gen:
            pass
    # HA TTS may log str(exception) at ERROR — keep body out of the message.
    assert "cut off" not in str(excinfo.value)
    assert excinfo.value.__cause__ is None
    post.assert_not_awaited()


@pytest.mark.asyncio
async def test_entity_stream_close_after_audio_raises(
    hass: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Socket closed after audio started → HomeAssistantError, no POST."""
    if tts_mod._TTSAudioRequest is None or tts_mod._TTSAudioResponse is None:
        pytest.skip("HA build lacks TTSAudioRequest/TTSAudioResponse")

    entry = MagicMock()
    entry.entry_id = "test-entry"
    entry.title = "Grok"
    entry.data = {"api_key": "k"}
    entry.options = {}

    entity = tts_mod.XAIGrokTTSEntity(entry, {"eve": "Eve"})
    entity.hass = hass

    async def partial_close(*args: Any, **kwargs: Any) -> AsyncGenerator[bytes]:
        yield b"partial"
        raise XAIVoiceError("xAI TTS WebSocket closed before audio.done")

    monkeypatch.setattr(tts_mod, "async_tts_stream", partial_close)
    monkeypatch.setattr(
        tts_mod, "async_get_clientsession", lambda _hass: MagicMock()
    )
    post = AsyncMock(return_value=b"should-not-run")
    monkeypatch.setattr(tts_mod, "async_tts", post)

    async def message_gen() -> AsyncGenerator[str]:
        yield "Hello."

    request = tts_mod._TTSAudioRequest("en", {ATTR_VOICE: "eve"}, message_gen())
    response = await entity.async_stream_tts_audio(request)
    with pytest.raises(
        HomeAssistantError,
        match="xAI streaming TTS failed after audio started: XAIVoiceError",
    ) as excinfo:
        async for _ in response.data_gen:
            pass
    assert "closed before audio.done" not in str(excinfo.value)
    assert excinfo.value.__cause__ is None
    post.assert_not_awaited()


def test_streaming_types_guard_exports() -> None:
    """Module keeps getattr guards for TTSAudioRequest/Response."""
    assert hasattr(tts_mod, "_TTSAudioRequest")
    assert hasattr(tts_mod, "_TTSAudioResponse")
    # Both CI legs (2026.7 / 2026.10) expose the streaming entity API.
    assert tts_mod._TTSAudioRequest is not None
    assert tts_mod._TTSAudioResponse is not None
    assert hasattr(tts_mod.XAIGrokTTSEntity, "async_stream_tts_audio")
