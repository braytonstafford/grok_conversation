"""TimeoutError handling for xAI voice HTTP helpers (#79)."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncGenerator
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from homeassistant.components.stt import (
    AudioBitRates,
    AudioChannels,
    AudioCodecs,
    AudioFormats,
    AudioSampleRates,
    SpeechMetadata,
    SpeechResultState,
)
from homeassistant.components.tts import ATTR_VOICE
from homeassistant.const import CONF_API_KEY
from homeassistant.core import HomeAssistant
from homeassistant.exceptions import HomeAssistantError
from ha_testing import MockConfigEntry

from custom_components.grok_conversation import stt as stt_mod
from custom_components.grok_conversation import tts as tts_mod
from custom_components.grok_conversation.config_flow import (
    RECOMMENDED_AI_TASK_OPTIONS,
    RECOMMENDED_CONVERSATION_OPTIONS,
    RECOMMENDED_PARENT_OPTIONS,
)
from custom_components.grok_conversation.const import DOMAIN
from custom_components.grok_conversation.voice_api import (
    XAIVoiceError,
    async_list_voices,
    async_stt,
    async_tts,
    async_validate_voice_access,
)
from custom_components.grok_conversation.voice_const import XAI_VOICES


def _raising_context(exc: BaseException) -> MagicMock:
    cm = MagicMock()
    cm.__aenter__ = AsyncMock(side_effect=exc)
    cm.__aexit__ = AsyncMock(return_value=None)
    return cm


def _session_raising(exc: BaseException) -> MagicMock:
    """Build a ClientSession mock whose get/post context managers raise ``exc``."""
    session = MagicMock()
    cm = _raising_context(exc)
    session.get.return_value = cm
    session.post.return_value = cm
    return session


def _ok_response(status: int = 200, *, body: bytes = b"mp3") -> MagicMock:
    resp = MagicMock()
    resp.status = status
    resp.headers = {"Content-Type": "audio/mpeg"}
    resp.read = AsyncMock(return_value=body)
    resp.text = AsyncMock(return_value="")
    resp.json = AsyncMock(return_value={})
    resp.__aenter__ = AsyncMock(return_value=resp)
    resp.__aexit__ = AsyncMock(return_value=None)
    return resp


@pytest.mark.asyncio
async def test_validate_voice_access_timeout_returns_false() -> None:
    """Probe timeouts become (False, detail) instead of raising (AC-1)."""
    ok, detail = await async_validate_voice_access(
        _session_raising(TimeoutError("total timeout")), "key"
    )
    assert ok is False
    assert "Could not reach xAI Voice API" in detail
    assert "total timeout" in detail


@pytest.mark.asyncio
async def test_validate_voice_access_timeout_on_voices_falls_through() -> None:
    """Voices-list TimeoutError still allows a successful TTS probe."""
    session = MagicMock()
    session.get.return_value = _raising_context(TimeoutError("voices timeout"))
    session.post.return_value = _ok_response()

    ok, detail = await async_validate_voice_access(session, "key")
    assert ok is True
    assert "TTS probe OK" in detail


@pytest.mark.asyncio
async def test_list_voices_timeout_falls_back_to_catalog() -> None:
    """list_voices TimeoutError returns the built-in catalog."""
    voices = await async_list_voices(
        _session_raising(TimeoutError("list timeout")), "key"
    )
    assert voices == dict(XAI_VOICES)


@pytest.mark.asyncio
async def test_async_tts_timeout_raises_xai_voice_error() -> None:
    """Unary TTS TimeoutError is wrapped as XAIVoiceError (AC-2)."""
    with pytest.raises(XAIVoiceError, match="network error"):
        await async_tts(
            _session_raising(TimeoutError("tts timeout")), "key", text="Hello"
        )


@pytest.mark.asyncio
async def test_async_stt_timeout_raises_xai_voice_error() -> None:
    """STT TimeoutError is wrapped as XAIVoiceError (AC-2)."""
    with pytest.raises(XAIVoiceError, match="network error"):
        await async_stt(
            _session_raising(TimeoutError("stt timeout")),
            "key",
            audio=b"\x00\x01" * 8,
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("fn", "kwargs"),
    [
        (async_validate_voice_access, {"api_key": "key"}),
        (async_list_voices, {"api_key": "key"}),
        (async_tts, {"api_key": "key", "text": "Hi"}),
        (async_stt, {"api_key": "key", "audio": b"\x00\x01" * 8}),
    ],
)
async def test_cancelled_error_is_not_swallowed(fn, kwargs) -> None:
    """asyncio.CancelledError must propagate (AC-3)."""
    with pytest.raises(asyncio.CancelledError):
        await fn(_session_raising(asyncio.CancelledError()), **kwargs)


@pytest.mark.asyncio
async def test_setup_continues_when_voice_probe_times_out(
    hass: HomeAssistant,
    mock_openai_client: MagicMock,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Voice probe TimeoutError leaves conversation/AI Task/TTS/STT loaded (AC-1)."""
    entry = MockConfigEntry(
        domain=DOMAIN,
        title="xAI Grok",
        data={CONF_API_KEY: "test-key"},
        options=dict(RECOMMENDED_PARENT_OPTIONS),
        version=1,
        minor_version=4,
        subentries_data=[
            {
                "subentry_type": "conversation",
                "title": "Grok Conversation",
                "data": dict(RECOMMENDED_CONVERSATION_OPTIONS),
                "unique_id": None,
            },
            {
                "subentry_type": "ai_task_data",
                "title": "Grok AI Task",
                "data": dict(RECOMMENDED_AI_TASK_OPTIONS),
                "unique_id": None,
            },
        ],
    )
    entry.add_to_hass(hass)

    async def _timeout_probe(session, api_key):  # noqa: ANN001, ARG001
        return await async_validate_voice_access(
            _session_raising(TimeoutError("probe timeout")),
            api_key,
        )

    with (
        patch(
            "custom_components.grok_conversation.openai.AsyncOpenAI",
            return_value=mock_openai_client,
        ),
        patch(
            "custom_components.grok_conversation.config_flow.openai.AsyncOpenAI",
            return_value=mock_openai_client,
        ),
        patch(
            "custom_components.grok_conversation.async_validate_voice_access",
            side_effect=_timeout_probe,
        ),
        patch(
            "custom_components.grok_conversation.get_async_client",
            return_value=None,
        ),
        patch(
            "custom_components.grok_conversation.config_flow.get_async_client",
            return_value=None,
        ),
    ):
        assert await hass.config_entries.async_setup(entry.entry_id)
        await hass.async_block_till_done()

    assert entry.state.value == "loaded"
    data = hass.data[DOMAIN][entry.entry_id]
    assert data["voice_ok"] is False
    assert "probe timeout" in data["voice_detail"]
    warning_records = [
        record
        for record in caplog.records
        if "xAI Voice API not available" in record.message
    ]
    assert warning_records
    assert all(record.levelno == logging.WARNING for record in warning_records)

    entity_ids = hass.states.async_entity_ids()
    assert any(eid.startswith("conversation.") for eid in entity_ids)
    assert any(eid.startswith("ai_task.") for eid in entity_ids)
    assert any(eid.startswith("tts.") for eid in entity_ids)
    assert any(eid.startswith("stt.") for eid in entity_ids)


@pytest.mark.asyncio
async def test_entity_stream_timeout_falls_back_to_post(
    hass: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Streaming TimeoutError before audio falls back to unary POST (AC-2)."""
    if tts_mod._TTSAudioRequest is None or tts_mod._TTSAudioResponse is None:
        pytest.skip("HA build lacks TTSAudioRequest/TTSAudioResponse")

    entry = MagicMock()
    entry.entry_id = "test-entry"
    entry.title = "Grok"
    entry.data = {"api_key": "k"}
    entry.options = {}

    entity = tts_mod.XAIGrokTTSEntity(entry, {"eve": "Eve"})
    entity.hass = hass

    async def timeout_stream(*args: Any, **kwargs: Any) -> AsyncGenerator[bytes]:
        text_parts = kwargs.get("text_parts")
        if text_parts is not None:
            async for _ in text_parts:
                pass
        raise XAIVoiceError("xAI TTS WebSocket connect timed out after 30s") from (
            TimeoutError("ws connect timeout")
        )
        yield b""  # pragma: no cover — make this an async generator

    monkeypatch.setattr(tts_mod, "async_tts_stream", timeout_stream)
    monkeypatch.setattr(
        tts_mod, "async_get_clientsession", lambda _hass: MagicMock()
    )
    monkeypatch.setattr(
        tts_mod, "async_tts", AsyncMock(return_value=b"post-after-timeout")
    )

    async def message_gen() -> AsyncGenerator[str]:
        yield "Fallback please."

    request = tts_mod._TTSAudioRequest("en", {ATTR_VOICE: "eve"}, message_gen())
    response = await entity.async_stream_tts_audio(request)
    assert [c async for c in response.data_gen] == [b"post-after-timeout"]
    tts_mod.async_tts.assert_awaited_once()
    assert tts_mod.async_tts.await_args.kwargs["text"] == "Fallback please."


@pytest.mark.asyncio
async def test_entity_stream_fallback_timeout_raises_home_assistant_error(
    hass: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Streaming failure + unary TimeoutError → HomeAssistantError (AC-2)."""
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
        text_parts = kwargs.get("text_parts")
        if text_parts is not None:
            async for _ in text_parts:
                pass
        raise XAIVoiceError("ws down")
        yield b""  # pragma: no cover — make this an async generator

    monkeypatch.setattr(tts_mod, "async_tts_stream", boom_stream)
    monkeypatch.setattr(
        tts_mod,
        "async_get_clientsession",
        lambda _hass: _session_raising(TimeoutError("post timeout")),
    )

    async def message_gen() -> AsyncGenerator[str]:
        yield "Fallback please."

    request = tts_mod._TTSAudioRequest("en", {ATTR_VOICE: "eve"}, message_gen())
    response = await entity.async_stream_tts_audio(request)
    with pytest.raises(HomeAssistantError, match="xAI TTS fallback error") as excinfo:
        async for _ in response.data_gen:
            pass
    # Message is metadata-only; cause suppressed so HA ERROR logs cannot leak
    # the original XAIVoiceError body via __cause__.
    assert "XAIVoiceError" in str(excinfo.value)
    assert excinfo.value.__cause__ is None


@pytest.mark.asyncio
async def test_stt_entity_timeout_returns_error(
    hass: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """STT entity maps TimeoutError via XAIVoiceError → ERROR (AC-2)."""
    entry = MagicMock()
    entry.entry_id = "test-entry"
    entry.title = "Grok"
    entry.data = {"api_key": "k"}
    entry.options = {}

    entity = stt_mod.XAIGrokSTTEntity(entry)
    entity.hass = hass

    monkeypatch.setattr(
        stt_mod,
        "async_get_clientsession",
        lambda _hass: _session_raising(TimeoutError("stt timeout")),
    )

    metadata = SpeechMetadata(
        language="en",
        format=AudioFormats.WAV,
        codec=AudioCodecs.PCM,
        bit_rate=AudioBitRates.BITRATE_16,
        sample_rate=AudioSampleRates.SAMPLERATE_16000,
        channel=AudioChannels.CHANNEL_MONO,
    )

    async def audio_stream() -> AsyncGenerator[bytes]:
        yield b"\x00\x01" * 8

    result = await entity.async_process_audio_stream(metadata, audio_stream())
    assert result.text is None
    assert result.result == SpeechResultState.ERROR
