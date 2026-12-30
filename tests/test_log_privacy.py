"""Regression: sensitive payloads must not appear in WARNING+ logs (#91)."""

from __future__ import annotations

import logging
from collections.abc import AsyncGenerator
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import voluptuous as vol
from homeassistant.components import ai_task, conversation
from homeassistant.components.conversation.chat_log import ChatLog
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
from homeassistant.core import Context, HomeAssistant
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers import entity_registry as er, llm, selector
from ha_testing import MockConfigEntry

from custom_components.grok_conversation import stt as stt_mod
from custom_components.grok_conversation import tts as tts_mod
from custom_components.grok_conversation.const import DOMAIN
from custom_components.grok_conversation.custom_tools import (
    CustomToolDefinition,
    CustomYamlTool,
)
from custom_components.grok_conversation.helpers import NativeFunctionExecutor
from custom_components.grok_conversation.log_privacy import exception_log_meta
from custom_components.grok_conversation.voice_api import XAIVoiceError
from test_ai_task import _completion_response, _structure_schema
from test_conversation import (
    _assert_absent_at_info_or_above,
    _conversation_entity,
    _formatted_log_record,
)


SENTINEL_MODEL = "SENTINEL_MODEL_OUTPUT_do_not_log_at_warning"
SENTINEL_TOOL = "SENTINEL_TOOL_RESULT_do_not_log_at_warning"
SENTINEL_VOICE = "SENTINEL_VOICE_PAYLOAD_do_not_log_at_warning"
SENTINEL_USER = "SENTINEL_USER_TEXT_do_not_log_at_warning"
SENTINEL_API = "SENTINEL_API_BODY_do_not_log_at_warning"


def _warning_plus_text(caplog: pytest.LogCaptureFixture) -> str:
    return "\n".join(
        _formatted_log_record(record)
        for record in caplog.records
        if record.levelno >= logging.WARNING
    )


def _debug_text(caplog: pytest.LogCaptureFixture) -> str:
    return "\n".join(
        record.getMessage()
        for record in caplog.records
        if record.levelno == logging.DEBUG
        and record.name.startswith("custom_components.grok_conversation")
    )


def _ai_task_entity_id(hass: HomeAssistant, entry: MockConfigEntry) -> str:
    registry = er.async_get(hass)
    return next(
        e.entity_id
        for e in registry.entities.values()
        if e.domain == "ai_task" and e.config_entry_id == entry.entry_id
    )


def test_exception_log_meta_omits_message() -> None:
    """Meta helper keeps type/status/request_id and drops the message body."""
    err = XAIVoiceError(
        f"xAI STT failed (502): {SENTINEL_VOICE}",
        status=502,
    )
    err.request_id = "req_test_1"  # type: ignore[attr-defined]
    meta = exception_log_meta(err)
    assert "XAIVoiceError" in meta
    assert "status=502" in meta
    assert "request_id=req_test_1" in meta
    assert SENTINEL_VOICE not in meta


async def test_ai_task_invalid_json_does_not_log_model_output(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_openai_client: MagicMock,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Structured generate_data ERROR logs omit the model response body (#91)."""
    entity_id = _ai_task_entity_id(hass, mock_config_entry)
    mock_openai_client.chat.completions.create = AsyncMock(
        return_value=_completion_response(f"NOT JSON {SENTINEL_MODEL}")
    )

    caplog.clear()
    with (
        caplog.at_level(logging.DEBUG),
        pytest.raises(HomeAssistantError, match="Error with Grok structured response"),
    ):
        await ai_task.async_generate_data(
            hass,
            task_name="Driveway check",
            entity_id=entity_id,
            instructions="How many cars?",
            structure=_structure_schema(
                {vol.Required("cars"): selector.selector({"number": {}})}
            ),
        )

    warning_plus = _warning_plus_text(caplog)
    assert "Failed to parse JSON response" in warning_plus
    assert "response_chars=" in warning_plus
    _assert_absent_at_info_or_above(caplog, SENTINEL_MODEL)
    assert SENTINEL_MODEL in _debug_text(caplog)


async def test_ai_task_non_dict_does_not_log_model_output(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_openai_client: MagicMock,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Non-dict structured response ERROR omits the model body (#91)."""
    entity_id = _ai_task_entity_id(hass, mock_config_entry)
    mock_openai_client.chat.completions.create = AsyncMock(
        return_value=_completion_response(f'["{SENTINEL_MODEL}"]')
    )

    caplog.clear()
    with (
        caplog.at_level(logging.DEBUG),
        pytest.raises(HomeAssistantError, match="Error with Grok structured response"),
    ):
        await ai_task.async_generate_data(
            hass,
            task_name="Driveway check",
            entity_id=entity_id,
            instructions="How many cars?",
            structure=_structure_schema(
                {vol.Required("cars"): selector.selector({"number": {}})}
            ),
        )

    warning_plus = _warning_plus_text(caplog)
    assert "Structured response was not a dict" in warning_plus
    assert "response_chars=" in warning_plus
    _assert_absent_at_info_or_above(caplog, SENTINEL_MODEL)
    assert SENTINEL_MODEL in _debug_text(caplog)


async def test_ai_task_unexpected_error_does_not_log_exception_body(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_openai_client: MagicMock,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """generate_data unexpected Exception ERROR logs type only (#91)."""
    from homeassistant.components.ai_task.const import DATA_COMPONENT

    entity_id = _ai_task_entity_id(hass, mock_config_entry)
    entity = hass.data[DATA_COMPONENT].get_entity(entity_id)
    assert entity is not None

    caplog.clear()
    with (
        caplog.at_level(logging.DEBUG),
        patch.object(
            entity,
            "_async_handle_chat_log",
            AsyncMock(side_effect=RuntimeError(f"boom {SENTINEL_API}")),
        ),
        pytest.raises(HomeAssistantError, match="Error talking to xAI"),
    ):
        await ai_task.async_generate_data(
            hass,
            task_name="Fail",
            entity_id=entity_id,
            instructions="Anything",
        )

    warning_plus = _warning_plus_text(caplog)
    assert "Error in AI Task generate_data" in warning_plus
    assert "RuntimeError" in warning_plus
    _assert_absent_at_info_or_above(caplog, SENTINEL_API)
    assert SENTINEL_API in _debug_text(caplog)


async def test_conversation_unexpected_error_does_not_log_user_text(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_openai_client: MagicMock,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Outer conversation handler ERROR omits exception payload text (#91)."""
    entity = _conversation_entity(hass, mock_config_entry)
    chat_log = ChatLog(hass=hass, conversation_id="conv-privacy-err")
    user_input = conversation.ConversationInput(
        text=SENTINEL_USER,
        context=Context(),
        conversation_id="conv-privacy-err",
        device_id=None,
        satellite_id=None,
        language="en",
        agent_id=entity.entity_id,
    )

    caplog.clear()
    with (
        caplog.at_level(logging.DEBUG),
        patch.object(
            entity,
            "_async_handle_message_inner",
            AsyncMock(side_effect=RuntimeError(f"inner boom {SENTINEL_USER}")),
        ),
    ):
        result = await entity._async_handle_message(user_input, chat_log)  # noqa: SLF001

    speech = result.response.speech.get("plain", {}).get("speech") or ""
    assert "unexpected error" in speech.lower()
    warning_plus = _warning_plus_text(caplog)
    assert "Unexpected error in conversation handler" in warning_plus
    assert "RuntimeError" in warning_plus
    _assert_absent_at_info_or_above(caplog, SENTINEL_USER)
    assert SENTINEL_USER in _debug_text(caplog)


async def test_model_failure_warning_omits_api_body(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_openai_client: MagicMock,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Primary-model OpenAIError WARNING logs meta only, not API body (#91)."""
    import openai

    entity = _conversation_entity(hass, mock_config_entry)
    chat_log = ChatLog(hass=hass, conversation_id="conv-privacy-fallback")
    chat_log.async_add_user_content(conversation.UserContent(content="hi"))

    err = openai.APIError(
        message=f"primary fail {SENTINEL_API}",
        request=MagicMock(),
        body={"error": {"message": SENTINEL_API}},
    )

    caplog.clear()
    with (
        caplog.at_level(logging.DEBUG),
        patch(
            "custom_components.grok_conversation.entity.async_chat_completion_stream",
            side_effect=err,
        ),
        patch(
            "custom_components.grok_conversation.entity.async_chat_completion",
            AsyncMock(side_effect=err),
        ),
        pytest.raises(HomeAssistantError, match="Error talking to xAI"),
    ):
        await entity._async_handle_chat_log(  # noqa: SLF001
            chat_log,
            model="grok-primary-test",
            options={"chat_model": "grok-primary-test"},
            messages=[
                {"role": "system", "content": "You are helpful."},
                {"role": "user", "content": "hi"},
            ],
            agent_id=entity.entity_id,
            service="conversation",
            fallback_model="",
        )

    warning_plus = _warning_plus_text(caplog)
    assert "failed" in warning_plus.lower()
    assert "APIError" in warning_plus
    _assert_absent_at_info_or_above(caplog, SENTINEL_API)
    assert SENTINEL_API in _debug_text(caplog)


async def test_stt_error_does_not_log_voice_payload(
    hass: HomeAssistant,
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """STT ERROR logs omit transcript/response body from XAIVoiceError (#91)."""
    entry = MagicMock()
    entry.entry_id = "test-entry"
    entry.title = "Grok"
    entry.data = {"api_key": "k"}
    entry.options = {}

    entity = stt_mod.XAIGrokSTTEntity(entry)
    entity.hass = hass

    async def _boom(*args: Any, **kwargs: Any) -> str:
        raise XAIVoiceError(
            f"Unexpected STT response: {SENTINEL_VOICE}",
            status=200,
        )

    monkeypatch.setattr(stt_mod, "async_get_clientsession", lambda _hass: MagicMock())
    monkeypatch.setattr(stt_mod, "async_stt", _boom)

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

    caplog.clear()
    with caplog.at_level(logging.DEBUG):
        result = await entity.async_process_audio_stream(metadata, audio_stream())

    assert result.result == SpeechResultState.ERROR
    warning_plus = _warning_plus_text(caplog)
    assert "xAI STT error" in warning_plus
    assert "XAIVoiceError" in warning_plus
    _assert_absent_at_info_or_above(caplog, SENTINEL_VOICE)
    assert SENTINEL_VOICE in _debug_text(caplog)


async def test_tts_error_does_not_log_voice_payload(
    hass: HomeAssistant,
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unary TTS ERROR logs omit response body / message text (#91)."""
    entry = MagicMock()
    entry.entry_id = "test-entry"
    entry.title = "Grok"
    entry.data = {"api_key": "k"}
    entry.options = {}

    entity = tts_mod.XAIGrokTTSEntity(entry, {"eve": "Eve"})
    entity.hass = hass

    async def _boom(*args: Any, **kwargs: Any) -> bytes:
        raise XAIVoiceError(
            f"xAI TTS failed (500): {SENTINEL_VOICE}",
            status=500,
        )

    monkeypatch.setattr(tts_mod, "async_get_clientsession", lambda _hass: MagicMock())
    monkeypatch.setattr(tts_mod, "async_tts", _boom)

    caplog.clear()
    with (
        caplog.at_level(logging.DEBUG),
        pytest.raises(HomeAssistantError) as excinfo,
    ):
        await entity.async_get_tts_audio(
            f"Speak {SENTINEL_USER}",
            "en",
            {ATTR_VOICE: "eve"},
        )

    assert SENTINEL_VOICE not in str(excinfo.value)
    assert "XAIVoiceError" in str(excinfo.value)
    assert excinfo.value.__cause__ is None
    warning_plus = _warning_plus_text(caplog)
    assert "xAI TTS error" in warning_plus
    assert "XAIVoiceError" in warning_plus
    _assert_absent_at_info_or_above(caplog, SENTINEL_VOICE, SENTINEL_USER)
    assert SENTINEL_VOICE in _debug_text(caplog)


async def test_tts_ha_pipeline_does_not_log_voice_payload(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """HA TTS manager ERROR path omits xAI response body (#91 MF1)."""
    from homeassistant.components import tts
    from homeassistant.components.tts.media_source import generate_media_source_id
    from homeassistant.helpers import entity_registry as er_mod

    registry = er_mod.async_get(hass)
    tts_entity_id = next(
        e.entity_id
        for e in registry.entities.values()
        if e.domain == "tts" and e.config_entry_id == mock_config_entry.entry_id
    )

    async def _boom(*args: Any, **kwargs: Any) -> bytes:
        raise XAIVoiceError(
            f"xAI TTS failed (502): {SENTINEL_VOICE}",
            status=502,
        )

    async def _boom_stream(*args: Any, **kwargs: Any) -> AsyncGenerator[bytes]:
        text_parts = kwargs.get("text_parts")
        if text_parts is not None:
            async for _ in text_parts:
                pass
        raise XAIVoiceError(
            f"xAI TTS stream error: {SENTINEL_VOICE}",
            status=502,
        )
        yield b""  # pragma: no cover

    monkeypatch.setattr(tts_mod, "async_get_clientsession", lambda _hass: MagicMock())
    monkeypatch.setattr(tts_mod, "async_tts", _boom)
    monkeypatch.setattr(tts_mod, "async_tts_stream", _boom_stream)

    spoken = f"Say {SENTINEL_USER}"
    media_id = generate_media_source_id(
        hass,
        message=spoken,
        engine=tts_entity_id,
        language="en",
        options={ATTR_VOICE: "eve"},
        cache=False,
    )

    caplog.clear()
    with caplog.at_level(logging.DEBUG):
        with pytest.raises(HomeAssistantError) as excinfo:
            await tts.async_get_media_source_audio(hass, media_id)
        await hass.async_block_till_done()

    assert SENTINEL_VOICE not in str(excinfo.value)
    assert "XAIVoiceError" in str(excinfo.value)
    # HA core logs "Error getting audio for …: %s" / "Error streaming tts: %s"
    # with str(exception) — that must stay metadata-only.
    ha_tts_errors = [
        _formatted_log_record(record)
        for record in caplog.records
        if record.levelno >= logging.WARNING
        and (
            "Error getting audio" in record.getMessage()
            or "Error streaming tts" in record.getMessage()
            or "xAI TTS" in record.getMessage()
        )
    ]
    assert ha_tts_errors, "expected HA TTS and/or integration error logs"
    _assert_absent_at_info_or_above(caplog, SENTINEL_VOICE)
    # Spoken text may appear truncated in HA's own unary log (first 32 chars);
    # only assert the xAI response sentinel never appears.
    assert SENTINEL_VOICE in _debug_text(caplog)


async def test_tts_stream_fallback_warning_omits_payload(
    hass: Any,
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Streaming TTS fallback WARNING omits voice error body (#91)."""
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
        raise XAIVoiceError(f"ws down {SENTINEL_VOICE}", status=503)
        yield b""  # pragma: no cover

    monkeypatch.setattr(tts_mod, "async_tts_stream", boom_stream)
    monkeypatch.setattr(
        tts_mod, "async_get_clientsession", lambda _hass: MagicMock()
    )
    monkeypatch.setattr(tts_mod, "async_tts", AsyncMock(return_value=b"post-ok"))

    async def message_gen() -> AsyncGenerator[str]:
        yield f"Hello {SENTINEL_USER}"

    request = tts_mod._TTSAudioRequest("en", {ATTR_VOICE: "eve"}, message_gen())

    caplog.clear()
    with caplog.at_level(logging.DEBUG):
        response = await entity.async_stream_tts_audio(request)
        assert [c async for c in response.data_gen] == [b"post-ok"]

    warning_plus = _warning_plus_text(caplog)
    assert "falling back to POST" in warning_plus
    _assert_absent_at_info_or_above(caplog, SENTINEL_VOICE, SENTINEL_USER)
    assert SENTINEL_VOICE in _debug_text(caplog)


async def test_native_service_error_does_not_log_tool_content(
    hass: HomeAssistant,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Native service executor ERROR omits HomeAssistantError payload (#91)."""
    executor = NativeFunctionExecutor()
    user_input = conversation.ConversationInput(
        text="unused",
        context=Context(),
        conversation_id="conv-tool-privacy",
        device_id=None,
        satellite_id=None,
        language="en",
        agent_id="conversation.test",
    )

    hass.states.async_set("light.kitchen", "off")

    async def _dummy(call):  # noqa: ANN001, ARG001
        return None

    hass.services.async_register("test_privacy", "boom", _dummy)

    caplog.clear()
    with (
        caplog.at_level(logging.DEBUG),
        patch(
            "homeassistant.core.ServiceRegistry.async_call",
            new=AsyncMock(
                side_effect=HomeAssistantError(f"service failed {SENTINEL_TOOL}")
            ),
        ),
    ):
        result = await executor.execute_service_single(
            hass,
            {"name": "execute_service_single"},
            {
                "domain": "test_privacy",
                "service": "boom",
                "service_data": {"entity_id": "light.kitchen"},
            },
            user_input,
            [{"entity_id": "light.kitchen"}],
        )

    assert result == {"error": f"service failed {SENTINEL_TOOL}"}
    warning_plus = _warning_plus_text(caplog)
    assert "Service call failed" in warning_plus
    assert "HomeAssistantError" in warning_plus
    _assert_absent_at_info_or_above(caplog, SENTINEL_TOOL)
    assert SENTINEL_TOOL in _debug_text(caplog)


async def test_ai_task_evaluate_invalid_json_does_not_log_model_output(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_openai_client: MagicMock,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """evaluate JSON parse ERROR omits model response body (#91)."""
    evaluate = getattr(ai_task.AITaskEntityFeature, "EVALUATE", None)
    if evaluate is None:
        pytest.skip("EVALUATE not present on this HA build")

    from homeassistant.components.ai_task.const import DATA_COMPONENT
    from test_ai_task_evaluate import _evaluation_task

    entity_id = _ai_task_entity_id(hass, mock_config_entry)
    entity = hass.data[DATA_COMPONENT].get_entity(entity_id)
    assert entity is not None
    entity._attr_supported_features = (  # noqa: SLF001
        ai_task.AITaskEntityFeature.GENERATE_DATA | evaluate
    )

    mock_openai_client.chat.completions.create = AsyncMock(
        return_value=_completion_response(f"NOT JSON {SENTINEL_MODEL}")
    )
    task = _evaluation_task(
        name="Delivery check",
        state="Left at the front door.",
        questions={
            "delivered": {"type": "noul", "instructions": "Has it arrived?"},
        },
    )

    caplog.clear()
    with (
        caplog.at_level(logging.DEBUG),
        pytest.raises(
            HomeAssistantError, match="Error with Grok evaluation structured response"
        ),
    ):
        await entity._async_evaluate(task)  # noqa: SLF001

    warning_plus = _warning_plus_text(caplog)
    assert "Failed to parse evaluation JSON" in warning_plus
    assert "response_chars=" in warning_plus
    _assert_absent_at_info_or_above(caplog, SENTINEL_MODEL)
    assert SENTINEL_MODEL in _debug_text(caplog)


async def test_document_upload_error_message_is_metadata_only(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_openai_client: MagicMock,
    caplog: pytest.LogCaptureFixture,
    tmp_path,
) -> None:
    """AI Task PDF upload failures raise metadata-only errors (#106)."""
    import openai
    from pathlib import Path

    entity_id = _ai_task_entity_id(hass, mock_config_entry)
    pdf_path = Path(tmp_path) / "notes.pdf"
    pdf_path.write_bytes(b"%PDF-1.4\n%sentinel upload")

    err = openai.APIError(
        message=f"upload boom {SENTINEL_API}",
        request=MagicMock(),
        body={"error": {"message": SENTINEL_API}},
    )
    err.status_code = 400  # type: ignore[attr-defined]
    err.request_id = "req_upload_privacy"  # type: ignore[attr-defined]
    mock_openai_client.files.create = AsyncMock(side_effect=err)

    caplog.clear()
    with (
        caplog.at_level(logging.DEBUG),
        patch(
            "homeassistant.components.media_source.async_resolve_media",
            return_value=MagicMock(
                url="http://example.com/notes.pdf",
                mime_type="application/pdf",
                path=pdf_path,
            ),
        ),
        pytest.raises(HomeAssistantError) as excinfo,
    ):
        await ai_task.async_generate_data(
            hass,
            task_name="Docs",
            entity_id=entity_id,
            instructions="Summarize",
            attachments=[
                {
                    "media_content_id": "media-source://media/notes.pdf",
                    "media_content_type": "application/pdf",
                }
            ],
        )

    message = str(excinfo.value)
    assert "Failed to upload document" in message
    assert "APIError" in message
    assert "status=400" in message
    assert "request_id=req_upload_privacy" in message
    assert SENTINEL_API not in message
    assert excinfo.value.__cause__ is None
    _assert_absent_at_info_or_above(caplog, SENTINEL_API)
    assert SENTINEL_API in _debug_text(caplog)


async def test_ai_task_evaluate_invalid_choice_omits_model_output(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_openai_client: MagicMock,
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """evaluate choice validation omits model choice text (#106)."""
    from homeassistant.components.ai_task.const import DATA_COMPONENT
    from test_ai_task_evaluate import (
        _ChoiceAnswer,
        _EvaluationTask,
        _EvaluationTaskResult,
        _HAS_EVALUATE,
        _HAS_EVALUATION_TYPES,
        _NoulAnswer,
        _REQUIRE_REAL_EVALUATION_TYPES,
        _ScoreAnswer,
        _evaluation_task,
    )

    if not (_REQUIRE_REAL_EVALUATION_TYPES or (_HAS_EVALUATION_TYPES and _HAS_EVALUATE)):
        monkeypatch.setattr(ai_task, "NoulAnswer", _NoulAnswer, raising=False)
        monkeypatch.setattr(ai_task, "ChoiceAnswer", _ChoiceAnswer, raising=False)
        monkeypatch.setattr(ai_task, "ScoreAnswer", _ScoreAnswer, raising=False)
        monkeypatch.setattr(
            ai_task, "EvaluationTaskResult", _EvaluationTaskResult, raising=False
        )
        monkeypatch.setattr(ai_task, "EvaluationTask", _EvaluationTask, raising=False)
        if not hasattr(ai_task.AITaskEntityFeature, "EVALUATE"):
            monkeypatch.setattr(
                ai_task.AITaskEntityFeature, "EVALUATE", 8, raising=False
            )

    evaluate = getattr(ai_task.AITaskEntityFeature, "EVALUATE", None)
    if evaluate is None:
        pytest.skip("EVALUATE not present on this HA build")

    entity_id = _ai_task_entity_id(hass, mock_config_entry)
    entity = hass.data[DATA_COMPONENT].get_entity(entity_id)
    assert entity is not None
    entity._attr_supported_features = (  # noqa: SLF001
        ai_task.AITaskEntityFeature.GENERATE_DATA | evaluate
    )

    mock_openai_client.chat.completions.create = AsyncMock(
        return_value=_completion_response(
            '{"location":{"choice":"'
            + SENTINEL_MODEL
            + '","probabilities":{"door":0.8,"other":0.2}}}'
        )
    )
    task = _evaluation_task(
        name="Delivery check",
        state="Left at the front door.",
        questions={
            "location": {
                "type": "choice",
                "instructions": "Where?",
                "criteria": {"door": "Front door", "other": "Elsewhere"},
            },
        },
    )

    caplog.clear()
    with (
        caplog.at_level(logging.DEBUG),
        pytest.raises(HomeAssistantError) as excinfo,
    ):
        await entity._async_evaluate(task)  # noqa: SLF001

    message = str(excinfo.value)
    assert "Grok evaluation choice for location" in message
    assert "one of" in message
    assert SENTINEL_MODEL not in message
    assert excinfo.value.__cause__ is None
    _assert_absent_at_info_or_above(caplog, SENTINEL_MODEL)
    assert SENTINEL_MODEL in _debug_text(caplog)


async def test_ai_task_evaluate_malformed_answer_omits_model_output(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_openai_client: MagicMock,
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """evaluate parse errors omit model values from raised messages (#106)."""
    from homeassistant.components.ai_task.const import DATA_COMPONENT
    from test_ai_task_evaluate import (
        _ChoiceAnswer,
        _EvaluationTask,
        _EvaluationTaskResult,
        _HAS_EVALUATE,
        _HAS_EVALUATION_TYPES,
        _NoulAnswer,
        _REQUIRE_REAL_EVALUATION_TYPES,
        _ScoreAnswer,
        _evaluation_task,
    )

    if not (_REQUIRE_REAL_EVALUATION_TYPES or (_HAS_EVALUATION_TYPES and _HAS_EVALUATE)):
        monkeypatch.setattr(ai_task, "NoulAnswer", _NoulAnswer, raising=False)
        monkeypatch.setattr(ai_task, "ChoiceAnswer", _ChoiceAnswer, raising=False)
        monkeypatch.setattr(ai_task, "ScoreAnswer", _ScoreAnswer, raising=False)
        monkeypatch.setattr(
            ai_task, "EvaluationTaskResult", _EvaluationTaskResult, raising=False
        )
        monkeypatch.setattr(ai_task, "EvaluationTask", _EvaluationTask, raising=False)
        if not hasattr(ai_task.AITaskEntityFeature, "EVALUATE"):
            monkeypatch.setattr(
                ai_task.AITaskEntityFeature, "EVALUATE", 8, raising=False
            )

    evaluate = getattr(ai_task.AITaskEntityFeature, "EVALUATE", None)
    if evaluate is None:
        pytest.skip("EVALUATE not present on this HA build")

    entity_id = _ai_task_entity_id(hass, mock_config_entry)
    entity = hass.data[DATA_COMPONENT].get_entity(entity_id)
    assert entity is not None
    entity._attr_supported_features = (  # noqa: SLF001
        ai_task.AITaskEntityFeature.GENERATE_DATA | evaluate
    )

    # Non-numeric noul embeds the sentinel in ValueError text.
    mock_openai_client.chat.completions.create = AsyncMock(
        return_value=_completion_response(
            '{"delivered":{"noul":"' + SENTINEL_MODEL + '"}}'
        )
    )
    task = _evaluation_task(
        name="Delivery check",
        state="Left at the front door.",
        questions={
            "delivered": {"type": "noul", "instructions": "Has it arrived?"},
        },
    )

    caplog.clear()
    with (
        caplog.at_level(logging.DEBUG),
        pytest.raises(HomeAssistantError) as excinfo,
    ):
        await entity._async_evaluate(task)  # noqa: SLF001

    message = str(excinfo.value)
    assert "Grok evaluation answer for delivered is malformed" in message
    assert SENTINEL_MODEL not in message
    assert excinfo.value.__cause__ is None
    _assert_absent_at_info_or_above(caplog, SENTINEL_MODEL)
    assert SENTINEL_MODEL in _debug_text(caplog)


async def test_service_call_error_message_is_metadata_only(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_openai_client: MagicMock,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Service/script path raises metadata-only HomeAssistantError (#91 SF1)."""
    import openai
    from homeassistant.helpers.script import Script

    from custom_components.grok_conversation.const import SERVICE_ASK

    mock_openai_client.chat.completions.create = AsyncMock(
        side_effect=openai.APIError(
            message=f"ask boom {SENTINEL_API}",
            request=MagicMock(),
            body={"error": {"message": SENTINEL_API}},
        )
    )

    script = Script(
        hass,
        [
            {
                "action": f"{DOMAIN}.{SERVICE_ASK}",
                "data": {
                    "config_entry": mock_config_entry.entry_id,
                    "instructions": "Be brief",
                    "input_data": f"Ask about {SENTINEL_USER}",
                },
                "response_variable": "ask_result",
            }
        ],
        "privacy ask",
        DOMAIN,
    )

    caplog.clear()
    with caplog.at_level(logging.DEBUG):
        with pytest.raises(HomeAssistantError) as excinfo:
            await script.async_run(context=Context())
        await hass.async_block_till_done()

    assert "Error in ask service" in str(excinfo.value)
    assert "APIError" in str(excinfo.value)
    assert SENTINEL_API not in str(excinfo.value)
    # Script runner logs "Error executing script …: %s" with str(exception).
    script_errors = [
        _formatted_log_record(record)
        for record in caplog.records
        if record.levelno >= logging.WARNING
        and "Error executing script" in record.getMessage()
    ]
    assert script_errors
    _assert_absent_at_info_or_above(caplog, SENTINEL_API, SENTINEL_USER)
    assert SENTINEL_API in _debug_text(caplog)


async def test_custom_tool_exception_does_not_log_tool_args(
    hass: HomeAssistant,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Custom tool ERROR path omits exception text that can carry args (#91)."""
    tool = CustomYamlTool(
        CustomToolDefinition(
            name="echo_secret",
            description="Echo",
            parameters={"type": "object", "properties": {}},
            action={"type": "template", "value_template": "ok"},
        )
    )

    class _Boom(Exception):
        pass

    ctx = llm.LLMContext(
        platform=DOMAIN,
        context=Context(),
        language="en",
        assistant="conversation",
        device_id=None,
    )

    caplog.clear()
    with (
        caplog.at_level(logging.DEBUG),
        patch(
            "custom_components.grok_conversation.custom_tools._validate_tool_args",
            side_effect=_Boom(f"args {SENTINEL_TOOL}"),
        ),
        pytest.raises(HomeAssistantError, match="Custom tool failed"),
    ):
        await tool.async_call(
            hass,
            llm.ToolInput(tool_name="echo_secret", tool_args={}),
            ctx,
        )

    warning_plus = _warning_plus_text(caplog)
    assert "Custom tool echo_secret failed" in warning_plus
    assert "_Boom" in warning_plus
    _assert_absent_at_info_or_above(caplog, SENTINEL_TOOL)
    assert SENTINEL_TOOL in _debug_text(caplog)
