"""Tests for PDF/document chat attachments (1.12.0)."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import openai
import pytest
from homeassistant.components import conversation
from homeassistant.components.conversation.chat_log import ChatLog
from homeassistant.core import Context, HomeAssistant
from homeassistant.exceptions import HomeAssistantError
from pytest_homeassistant_custom_component.common import MockConfigEntry

from custom_components.grok_conversation.api_helpers import (
    content_parts_to_responses,
    is_document_attachment_mime,
    sniff_pdf_bytes,
)
from custom_components.grok_conversation.const import (
    CONF_CHAT_MODEL,
    CONF_FALLBACK_MODEL,
    CONF_INTERACTION_MODE,
    CONF_LIVE_SEARCH,
    CONF_LIVE_SEARCH_STRATEGY,
    DOCUMENT_MAX_FILES,
    DOCUMENT_MAX_TOTAL_BYTES,
    LIVE_SEARCH_STRATEGY_INLINE,
    LIVE_SEARCH_STRATEGY_PRESEARCH,
    MODE_CHAT_ONLY,
)
from custom_components.grok_conversation.entity import PreparedAttachments

from test_ai_task import _responses_like
from test_conversation import _completion_response, _conversation_entity, _streaming_create_mock


def test_sniff_pdf_bytes() -> None:
    """PDF magic detection."""
    assert sniff_pdf_bytes(b"%PDF-1.7\n...")
    assert not sniff_pdf_bytes(b"not pdf")


def test_is_document_attachment_mime() -> None:
    """MIME + extension allowlist for documents."""
    assert is_document_attachment_mime("application/pdf")
    assert is_document_attachment_mime("text/plain")
    assert is_document_attachment_mime("application/json")
    assert is_document_attachment_mime(None, Path("notes.md"))
    assert is_document_attachment_mime("text/x-python", Path("main.py"))
    assert not is_document_attachment_mime("application/octet-stream", Path("x.bin"))
    assert not is_document_attachment_mime("image/png")


def test_content_parts_to_responses_remaps_images_and_keeps_files() -> None:
    """Chat Completions image_url parts become Responses input_image."""
    parts = content_parts_to_responses(
        [
            {"type": "text", "text": "Read this"},
            {
                "type": "image_url",
                "image_url": {"url": "data:image/jpeg;base64,abc", "detail": "auto"},
            },
            {"type": "input_file", "file_id": "file_1"},
        ]
    )
    assert parts[0] == {"type": "input_text", "text": "Read this"}
    assert parts[1]["type"] == "input_image"
    assert parts[1]["image_url"] == "data:image/jpeg;base64,abc"
    assert parts[2] == {"type": "input_file", "file_id": "file_1"}


async def test_image_attachments_still_use_chat_completions(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_openai_client: MagicMock,
) -> None:
    """Image-only turns keep the Chat Completions path (no Files upload)."""
    entity = _conversation_entity(hass, mock_config_entry)
    mock_openai_client.chat.completions.create = _streaming_create_mock(
        [_completion_response("Two cars")]
    )
    mock_openai_client.responses.create = AsyncMock(
        side_effect=AssertionError("image-only must not use Responses")
    )

    image = MagicMock()
    image.mime_type = "image/jpeg"
    image.path = Path("/tmp/does-not-matter.jpg")

    prepared = PreparedAttachments(
        parts=[
            {
                "type": "image_url",
                "image_url": {
                    "url": "data:image/jpeg;base64,ZmFrZQ==",
                    "detail": "auto",
                },
            }
        ],
        has_images=True,
        has_documents=False,
    )

    chat_log = ChatLog(hass=hass, conversation_id="conv-img-only")
    chat_log.async_add_user_content(
        conversation.UserContent(content="How many cars?", attachments=[image])
    )

    async def _fake_prepare(attachments, client):  # noqa: ANN001
        return prepared

    object.__setattr__(entity, "_async_prepare_attachments", _fake_prepare)

    await entity._async_handle_chat_log(  # noqa: SLF001
        chat_log,
        model="grok-4.3-latest",
        options={CONF_CHAT_MODEL: "grok-4.3-latest", CONF_FALLBACK_MODEL: ""},
        messages=[
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "How many cars?"},
        ],
        agent_id=entity.entity_id,
        service="conversation",
        fallback_model="",
    )

    assert mock_openai_client.chat.completions.create.await_count == 1
    assert mock_openai_client.files.create.await_count == 0
    assert mock_openai_client.responses.create.await_count == 0


async def test_document_attachments_force_responses_path(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_openai_client: MagicMock,
    tmp_path: Path,
) -> None:
    """Document attachments upload + Responses input_file (conversation path)."""
    entity = _conversation_entity(hass, mock_config_entry)
    pdf_path = tmp_path / "report.pdf"
    pdf_path.write_bytes(b"%PDF-1.4\nhello")

    mock_openai_client.files.create = AsyncMock(
        return_value=MagicMock(id="file_conv_1")
    )
    mock_openai_client.responses.create = AsyncMock(
        return_value=_responses_like("Revenue was $1M.")
    )
    mock_openai_client.chat.completions.create = AsyncMock(
        side_effect=AssertionError("documents require Responses")
    )

    attachment = MagicMock()
    attachment.mime_type = "application/pdf"
    attachment.path = pdf_path

    chat_log = ChatLog(hass=hass, conversation_id="conv-pdf")
    chat_log.async_add_user_content(
        conversation.UserContent(content="What was revenue?", attachments=[attachment])
    )

    await entity._async_handle_chat_log(  # noqa: SLF001
        chat_log,
        model="grok-4.3-latest",
        options={CONF_CHAT_MODEL: "grok-4.3-latest", CONF_FALLBACK_MODEL: ""},
        agent_id=entity.entity_id,
        service="conversation",
        fallback_model="",
    )

    mock_openai_client.files.create.assert_awaited()
    kwargs = mock_openai_client.responses.create.await_args.kwargs
    flat_parts: list = []
    for item in kwargs["input"]:
        if isinstance(item, dict) and isinstance(item.get("content"), list):
            flat_parts.extend(item["content"])
    assert any(
        p.get("type") == "input_file" and p.get("file_id") == "file_conv_1"
        for p in flat_parts
    )
    assert any(
        isinstance(c, conversation.AssistantContent)
        and c.content == "Revenue was $1M."
        for c in chat_log.content
    )


async def test_too_many_documents_raises(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_openai_client: MagicMock,
    tmp_path: Path,
) -> None:
    """More than DOCUMENT_MAX_FILES documents are rejected."""
    entity = _conversation_entity(hass, mock_config_entry)
    attachments = []
    for i in range(DOCUMENT_MAX_FILES + 1):
        path = tmp_path / f"doc{i}.txt"
        path.write_text(f"doc {i}")
        att = MagicMock()
        att.mime_type = "text/plain"
        att.path = path
        attachments.append(att)

    with pytest.raises(HomeAssistantError, match=str(DOCUMENT_MAX_FILES)):
        await entity._async_prepare_attachments(  # noqa: SLF001
            attachments, mock_openai_client
        )
    mock_openai_client.files.create.assert_not_called()


async def test_document_aggregate_size_raises(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_openai_client: MagicMock,
    tmp_path: Path,
) -> None:
    """Aggregate document size over the turn limit is rejected."""
    from custom_components.grok_conversation.const import DOCUMENT_MAX_BYTES

    entity = _conversation_entity(hass, mock_config_entry)
    # Three files under the per-file 50 MB cap that together exceed 100 MB.
    chunk = (DOCUMENT_MAX_TOTAL_BYTES // 3) + 1
    assert chunk < DOCUMENT_MAX_BYTES
    attachments = []
    for i in range(3):
        path = tmp_path / f"big{i}.txt"
        with path.open("wb") as handle:
            handle.write(b"x")
            handle.truncate(chunk)
        att = MagicMock()
        att.mime_type = "text/plain"
        att.path = path
        attachments.append(att)

    mock_openai_client.files.delete = AsyncMock()
    with pytest.raises(HomeAssistantError, match="100 MB"):
        await entity._async_prepare_attachments(  # noqa: SLF001
            attachments, mock_openai_client
        )
    # First two may upload before the third trips the aggregate cap;
    # prepare cleans them up on failure.
    assert mock_openai_client.files.create.await_count == 2
    assert mock_openai_client.files.delete.await_count == 2


async def test_uploaded_files_deleted_after_success(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_openai_client: MagicMock,
    tmp_path: Path,
) -> None:
    """Successful document turns delete uploaded file ids afterward."""
    entity = _conversation_entity(hass, mock_config_entry)
    pdf_path = tmp_path / "ok.pdf"
    pdf_path.write_bytes(b"%PDF-1.4\nok")
    mock_openai_client.files.create = AsyncMock(
        return_value=MagicMock(id="file_ok_1")
    )
    mock_openai_client.files.delete = AsyncMock()
    mock_openai_client.responses.create = AsyncMock(
        return_value=_responses_like("Done.")
    )

    attachment = MagicMock()
    attachment.mime_type = "application/pdf"
    attachment.path = pdf_path
    chat_log = ChatLog(hass=hass, conversation_id="conv-cleanup-ok")
    chat_log.async_add_user_content(
        conversation.UserContent(content="Summarize", attachments=[attachment])
    )

    await entity._async_handle_chat_log(  # noqa: SLF001
        chat_log,
        model="grok-4.3-latest",
        options={CONF_CHAT_MODEL: "grok-4.3-latest", CONF_FALLBACK_MODEL: ""},
        agent_id=entity.entity_id,
        service="conversation",
        fallback_model="",
    )

    mock_openai_client.files.delete.assert_awaited_with("file_ok_1")


async def test_uploaded_files_deleted_after_model_error(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_openai_client: MagicMock,
    tmp_path: Path,
) -> None:
    """Failed Responses calls still delete uploaded file ids."""
    entity = _conversation_entity(hass, mock_config_entry)
    pdf_path = tmp_path / "err.pdf"
    pdf_path.write_bytes(b"%PDF-1.4\nerr")
    mock_openai_client.files.create = AsyncMock(
        return_value=MagicMock(id="file_err_1")
    )
    mock_openai_client.files.delete = AsyncMock()
    mock_openai_client.responses.create = AsyncMock(
        side_effect=openai.APIError(
            message="boom",
            request=MagicMock(),
            body=None,
        )
    )

    attachment = MagicMock()
    attachment.mime_type = "application/pdf"
    attachment.path = pdf_path
    chat_log = ChatLog(hass=hass, conversation_id="conv-cleanup-err")
    chat_log.async_add_user_content(
        conversation.UserContent(content="Summarize", attachments=[attachment])
    )

    with pytest.raises(HomeAssistantError, match="Error talking to xAI"):
        await entity._async_handle_chat_log(  # noqa: SLF001
            chat_log,
            model="grok-4.3-latest",
            options={CONF_CHAT_MODEL: "grok-4.3-latest", CONF_FALLBACK_MODEL: ""},
            agent_id=entity.entity_id,
            service="conversation",
            fallback_model="",
        )

    mock_openai_client.files.delete.assert_awaited_with("file_err_1")


async def test_file_delete_failure_is_swallowed(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_openai_client: MagicMock,
    tmp_path: Path,
) -> None:
    """A failed files.delete must not raise out of the turn."""
    entity = _conversation_entity(hass, mock_config_entry)
    pdf_path = tmp_path / "del.pdf"
    pdf_path.write_bytes(b"%PDF-1.4\ndel")
    mock_openai_client.files.create = AsyncMock(
        return_value=MagicMock(id="file_del_1")
    )
    mock_openai_client.files.delete = AsyncMock(side_effect=RuntimeError("nope"))
    mock_openai_client.responses.create = AsyncMock(
        return_value=_responses_like("Still ok.")
    )

    attachment = MagicMock()
    attachment.mime_type = "application/pdf"
    attachment.path = pdf_path
    chat_log = ChatLog(hass=hass, conversation_id="conv-cleanup-soft")
    chat_log.async_add_user_content(
        conversation.UserContent(content="Summarize", attachments=[attachment])
    )

    await entity._async_handle_chat_log(  # noqa: SLF001
        chat_log,
        model="grok-4.3-latest",
        options={CONF_CHAT_MODEL: "grok-4.3-latest", CONF_FALLBACK_MODEL: ""},
        agent_id=entity.entity_id,
        service="conversation",
        fallback_model="",
    )
    mock_openai_client.files.delete.assert_awaited()


async def test_presearch_with_attachments_skips_early_return(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_openai_client: MagicMock,
    tmp_path: Path,
) -> None:
    """Pre-search without HA tools must not drop attachments via early return."""
    from tests.conftest import update_conversation_options

    update_conversation_options(
        hass,
        mock_config_entry,
        **{
            CONF_LIVE_SEARCH: "web",
            CONF_LIVE_SEARCH_STRATEGY: LIVE_SEARCH_STRATEGY_PRESEARCH,
            CONF_INTERACTION_MODE: MODE_CHAT_ONLY,
        },
    )
    with (
        patch(
            "custom_components.grok_conversation.openai.AsyncOpenAI",
            return_value=mock_openai_client,
        ),
        patch(
            "custom_components.grok_conversation.async_validate_voice_access",
            return_value=(True, "ok"),
        ),
        patch(
            "custom_components.grok_conversation.get_async_client",
            return_value=None,
        ),
    ):
        assert await hass.config_entries.async_reload(mock_config_entry.entry_id)
        await hass.async_block_till_done()
    mock_config_entry.runtime_data = mock_openai_client

    pdf_path = tmp_path / "news.pdf"
    pdf_path.write_bytes(b"%PDF-1.4\nnews")
    mock_openai_client.files.create = AsyncMock(
        return_value=MagicMock(id="file_pre_1")
    )
    mock_openai_client.files.delete = AsyncMock()
    # First Responses call = presearch brief; second = document turn.
    mock_openai_client.responses.create = AsyncMock(
        side_effect=[
            _responses_like("Search brief about news."),
            _responses_like("Answer from the PDF."),
        ]
    )
    mock_openai_client.chat.completions.create = AsyncMock(
        side_effect=AssertionError("document turn must use Responses")
    )

    entity = _conversation_entity(hass, mock_config_entry)
    attachment = MagicMock()
    attachment.mime_type = "application/pdf"
    attachment.path = pdf_path
    chat_log = ChatLog(hass=hass, conversation_id="conv-presearch-attach")
    chat_log.async_add_user_content(
        conversation.UserContent(
            content="What is the latest news?", attachments=[attachment]
        )
    )
    user_input = conversation.ConversationInput(
        text="What is the latest news?",
        context=Context(),
        conversation_id="conv-presearch-attach",
        device_id=None,
        satellite_id=None,
        language="en",
        agent_id=entity.entity_id,
    )
    result = await entity._async_handle_message_inner(user_input, chat_log)  # noqa: SLF001
    speech = result.response.speech.get("plain", {}).get("speech") or ""
    assert "Answer from the PDF" in speech
    assert mock_openai_client.responses.create.await_count == 2
    mock_openai_client.files.create.assert_awaited()
    mock_openai_client.files.delete.assert_awaited_with("file_pre_1")


async def test_documents_with_inline_search(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_openai_client: MagicMock,
    tmp_path: Path,
) -> None:
    """In-loop search + document attachments share one Responses request."""
    entity = _conversation_entity(hass, mock_config_entry)
    pdf_path = tmp_path / "inline.pdf"
    pdf_path.write_bytes(b"%PDF-1.4\ninline")
    mock_openai_client.files.create = AsyncMock(
        return_value=MagicMock(id="file_inline_1")
    )
    mock_openai_client.files.delete = AsyncMock()
    mock_openai_client.responses.create = AsyncMock(
        return_value=_responses_like("Inline + PDF answer.")
    )

    attachment = MagicMock()
    attachment.mime_type = "application/pdf"
    attachment.path = pdf_path
    chat_log = ChatLog(hass=hass, conversation_id="conv-inline-doc")
    chat_log.async_add_user_content(
        conversation.UserContent(content="News in this PDF?", attachments=[attachment])
    )

    await entity._async_handle_chat_log(  # noqa: SLF001
        chat_log,
        model="grok-4.3-latest",
        options={CONF_CHAT_MODEL: "grok-4.3-latest", CONF_FALLBACK_MODEL: ""},
        agent_id=entity.entity_id,
        service="conversation",
        fallback_model="",
        inline_live_search="web",
        show_citations=False,
        search_filters={},
    )

    kwargs = mock_openai_client.responses.create.await_args.kwargs
    tool_types = {t.get("type") for t in (kwargs.get("tools") or [])}
    assert "web_search" in tool_types
    flat: list = []
    for item in kwargs["input"]:
        if isinstance(item, dict) and isinstance(item.get("content"), list):
            flat.extend(item["content"])
    assert any(
        p.get("type") == "input_file" and p.get("file_id") == "file_inline_1"
        for p in flat
    )
    mock_openai_client.files.delete.assert_awaited_with("file_inline_1")


async def test_documents_stream_final_text_via_delta(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_openai_client: MagicMock,
    tmp_path: Path,
) -> None:
    """Document answers are painted through the Assist delta stream."""
    entity = _conversation_entity(hass, mock_config_entry)
    assert getattr(entity, "supports_streaming", False) is True
    answer = "Revenue from the attached report was $2M."
    pdf_path = tmp_path / "stream.pdf"
    pdf_path.write_bytes(b"%PDF-1.4\nstream")
    mock_openai_client.files.create = AsyncMock(
        return_value=MagicMock(id="file_stream_1")
    )
    mock_openai_client.files.delete = AsyncMock()
    mock_openai_client.responses.create = AsyncMock(
        return_value=_responses_like(answer)
    )

    seen: list[dict[str, Any]] = []

    def _listener(chat_log: ChatLog, delta: dict[str, Any]) -> None:
        seen.append(dict(delta))

    attachment = MagicMock()
    attachment.mime_type = "application/pdf"
    attachment.path = pdf_path
    chat_log = ChatLog(hass=hass, conversation_id="conv-doc-stream")
    chat_log.delta_listener = _listener
    chat_log.async_add_user_content(
        conversation.UserContent(content="Revenue?", attachments=[attachment])
    )

    await entity._async_handle_chat_log(  # noqa: SLF001
        chat_log,
        model="grok-4.3-latest",
        options={CONF_CHAT_MODEL: "grok-4.3-latest", CONF_FALLBACK_MODEL: ""},
        agent_id=entity.entity_id,
        service="conversation",
        fallback_model="",
    )

    content_bits = "".join(
        d["content"] for d in seen if isinstance(d.get("content"), str)
    )
    assert content_bits == answer
    mock_openai_client.files.delete.assert_awaited_with("file_stream_1")
