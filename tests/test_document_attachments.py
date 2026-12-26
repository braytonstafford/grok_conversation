"""Tests for PDF/document chat attachments (1.12.0)."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest
from homeassistant.components import conversation
from homeassistant.components.conversation.chat_log import ChatLog
from homeassistant.core import HomeAssistant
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
    DOCUMENT_MAX_FILES,
    DOCUMENT_MAX_TOTAL_BYTES,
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

    with pytest.raises(HomeAssistantError, match="100 MB"):
        await entity._async_prepare_attachments(  # noqa: SLF001
            attachments, mock_openai_client
        )
    # First two may upload before the third trips the aggregate cap.
    assert mock_openai_client.files.create.await_count < 3
