"""Tests for xAI WebSocket streaming TTS + HA async_stream_tts_audio."""

from __future__ import annotations

import base64
import json
from collections.abc import AsyncGenerator
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from aiohttp import WSMsgType
from homeassistant.components.tts import ATTR_VOICE
from homeassistant.exceptions import HomeAssistantError

from custom_components.grok_conversation import tts as tts_mod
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
    """Minimal aiohttp ClientWebSocketResponse stand-in."""

    def __init__(self, inbound: list[_FakeWSMessage]) -> None:
        self._inbound = list(inbound)
        self.sent: list[Any] = []
        self.closed = False

    async def send_json(self, data: Any) -> None:
        self.sent.append(data)

    def __aiter__(self):
        return self

    async def __anext__(self) -> _FakeWSMessage:
        if not self._inbound:
            raise StopAsyncIteration
        return self._inbound.pop(0)

    def exception(self) -> Exception | None:
        return RuntimeError("ws boom")


class _FakeWSContext:
    def __init__(self, ws: _FakeWS) -> None:
        self._ws = ws

    async def __aenter__(self) -> _FakeWS:
        return self._ws

    async def __aexit__(self, *args: Any) -> None:
        return None


async def _agen(*parts: str) -> AsyncGenerator[str]:
    for part in parts:
        yield part


@pytest.mark.asyncio
async def test_async_tts_stream_yields_audio_deltas() -> None:
    """WebSocket text.delta/text.done → audio.delta bytes then audio.done."""
    audio_a = b"ID3fake-a"
    audio_b = b"more-mp3"
    inbound = [
        _FakeWSMessage(
            WSMsgType.TEXT,
            json.dumps(
                {
                    "type": "audio.delta",
                    "delta": base64.b64encode(audio_a).decode(),
                }
            ),
        ),
        _FakeWSMessage(
            WSMsgType.TEXT,
            json.dumps(
                {
                    "type": "audio.delta",
                    "delta": base64.b64encode(audio_b).decode(),
                }
            ),
        ),
        _FakeWSMessage(
            WSMsgType.TEXT, json.dumps({"type": "audio.done", "trace_id": "t1"})
        ),
    ]
    ws = _FakeWS(inbound)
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


@pytest.mark.asyncio
async def test_async_tts_stream_empty_text_raises() -> None:
    """Empty message parts raise before text.done."""
    session = MagicMock()
    session.ws_connect = MagicMock(return_value=_FakeWSContext(_FakeWS([])))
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
    with pytest.raises(HomeAssistantError, match="cut off"):
        async for _ in response.data_gen:
            pass
    post.assert_not_awaited()


def test_streaming_types_guard_exports() -> None:
    """Module keeps getattr guards for TTSAudioRequest/Response."""
    assert hasattr(tts_mod, "_TTSAudioRequest")
    assert hasattr(tts_mod, "_TTSAudioResponse")
    # Both CI legs (2026.7 / 2026.10) expose the streaming entity API.
    assert tts_mod._TTSAudioRequest is not None
    assert tts_mod._TTSAudioResponse is not None
    assert hasattr(tts_mod.XAIGrokTTSEntity, "async_stream_tts_audio")
