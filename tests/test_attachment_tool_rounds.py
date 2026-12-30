"""Regression: user-turn attachments survive Chat Completions / Responses tool rounds (#84)."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import openai
import pytest
import voluptuous as vol
from homeassistant.components import conversation
from homeassistant.components.conversation.chat_log import ChatLog
from homeassistant.core import HomeAssistant
from homeassistant.helpers import entity_registry as er, selector
from ha_testing import MockConfigEntry

from custom_components.grok_conversation.const import (
    CONF_CHAT_MODEL,
    CONF_FALLBACK_MODEL,
)
from custom_components.grok_conversation.entity import PreparedAttachments

from test_ai_task import (
    _ai_task_entity,
    _assert_responses_text_format,
    _responses_like,
    _structure_schema,
)
from test_conversation import (
    _ReadOnlyRecordingTool,
    _RecordingTool,
    _completion_response,
    _conversation_entity,
    _mock_llm_api,
    _streaming_create_mock,
    _tool_call,
)

IMAGE_PART = {
    "type": "image_url",
    "image_url": {
        "url": "data:image/jpeg;base64,ZmFrZQ==",
        "detail": "auto",
    },
}


@pytest.fixture
def ai_task_entity_id(hass: HomeAssistant, mock_config_entry: MockConfigEntry) -> str:
    """Return the AI Task entity id created for the default subentry."""
    registry = er.async_get(hass)
    entities = [
        e
        for e in registry.entities.values()
        if e.domain == "ai_task" and e.config_entry_id == mock_config_entry.entry_id
    ]
    assert entities, "Expected an ai_task entity from the default subentry"
    return entities[0].entity_id


def _count_image_url_parts(messages: list[dict[str, Any]]) -> int:
    """Count image_url parts across all user messages in a Chat Completions request."""
    count = 0
    for message in messages:
        if message.get("role") != "user":
            continue
        content = message.get("content")
        if isinstance(content, list):
            count += sum(
                1
                for part in content
                if isinstance(part, dict) and part.get("type") == "image_url"
            )
    return count


def _last_user_content(messages: list[dict[str, Any]]) -> Any:
    for message in reversed(messages):
        if message.get("role") == "user":
            return message.get("content")
    return None


def _input_file_ids(input_items: list[Any]) -> list[str]:
    """Collect Responses input_file ids from an input payload."""
    ids: list[str] = []
    for item in input_items:
        if not isinstance(item, dict):
            continue
        content = item.get("content")
        if not isinstance(content, list):
            continue
        for part in content:
            if isinstance(part, dict) and part.get("type") == "input_file":
                file_id = part.get("file_id")
                if file_id:
                    ids.append(str(file_id))
    return ids


def _fake_image_prepare(entity: Any, parts: list[dict[str, Any]] | None = None) -> None:
    """Stub attachment prep so tests avoid reading real image bytes."""

    prepared = PreparedAttachments(
        parts=list(parts or [IMAGE_PART]),
        has_images=True,
        has_documents=False,
    )

    async def _fake_prepare(attachments, client):  # noqa: ANN001, ARG001
        return prepared

    object.__setattr__(entity, "_async_prepare_attachments", _fake_prepare)


async def test_chat_completions_image_survives_tool_rounds_nonstream(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_openai_client: MagicMock,
    ai_task_entity_id: str,
) -> None:
    """Non-streaming Chat Completions keeps the image on every tool round (#84 AC-1)."""
    tool = _RecordingTool()
    entity = _ai_task_entity(hass, ai_task_entity_id)
    _fake_image_prepare(entity)

    mock_openai_client.chat.completions.create = AsyncMock(
        side_effect=[
            _completion_response(
                "checking",
                tool_calls=[_tool_call("test_light", '{"action":"status"}')],
            ),
            _completion_response("Two cars in the driveway."),
        ]
    )
    mock_openai_client.responses.create = AsyncMock(
        side_effect=AssertionError("image-only turns use Chat Completions")
    )

    image = MagicMock()
    image.mime_type = "image/jpeg"
    image.path = Path("/tmp/driveway.jpg")
    chat_log = ChatLog(hass=hass, conversation_id="att-cc-nonstream")
    chat_log.llm_api = _mock_llm_api(hass, tool)
    chat_log.async_add_user_content(
        conversation.UserContent(content="How many cars?", attachments=[image])
    )

    await entity._async_handle_chat_log(  # noqa: SLF001
        chat_log,
        model="grok-4.3-latest",
        options={CONF_CHAT_MODEL: "grok-4.3-latest", CONF_FALLBACK_MODEL: ""},
        messages=[
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "How many cars?"},
        ],
        agent_id=entity.entity_id,
        service="ai_task",
        fallback_model="",
    )

    assert tool.calls == [{"action": "status"}]
    assert mock_openai_client.chat.completions.create.await_count == 2
    for call in mock_openai_client.chat.completions.create.await_args_list:
        assert call.kwargs.get("stream") in (None, False)
        assert _count_image_url_parts(call.kwargs["messages"]) == 1


async def test_chat_completions_image_survives_tool_rounds_stream(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_openai_client: MagicMock,
) -> None:
    """Streaming Chat Completions keeps the image on every tool round (#84 AC-1)."""
    tool = _RecordingTool()
    entity = _conversation_entity(hass, mock_config_entry)
    assert getattr(entity, "supports_streaming", False) is True
    _fake_image_prepare(entity)

    mock_openai_client.chat.completions.create = _streaming_create_mock(
        [
            _completion_response(
                tool_calls=[_tool_call("test_light", '{"action":"status"}')]
            ),
            _completion_response("Two cars."),
        ]
    )
    mock_openai_client.responses.create = AsyncMock(
        side_effect=AssertionError("image-only turns use Chat Completions")
    )

    image = MagicMock()
    image.mime_type = "image/jpeg"
    image.path = Path("/tmp/driveway.jpg")
    chat_log = ChatLog(hass=hass, conversation_id="att-cc-stream")
    chat_log.llm_api = _mock_llm_api(hass, tool)
    chat_log.async_add_user_content(
        conversation.UserContent(content="How many cars?", attachments=[image])
    )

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

    assert tool.calls == [{"action": "status"}]
    assert mock_openai_client.chat.completions.create.await_count == 2
    for call in mock_openai_client.chat.completions.create.await_args_list:
        assert call.kwargs.get("stream") is True
        assert _count_image_url_parts(call.kwargs["messages"]) == 1


async def test_chat_completions_list_user_content_gets_attachment(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_openai_client: MagicMock,
    ai_task_entity_id: str,
) -> None:
    """User content that is already a list still receives the attachment (#84 AC-2)."""
    tool = _RecordingTool()
    entity = _ai_task_entity(hass, ai_task_entity_id)
    _fake_image_prepare(entity)

    mock_openai_client.chat.completions.create = AsyncMock(
        side_effect=[
            _completion_response(
                "checking",
                tool_calls=[_tool_call("test_light", '{"action":"status"}')],
            ),
            _completion_response("One car."),
        ]
    )

    image = MagicMock()
    image.mime_type = "image/jpeg"
    image.path = Path("/tmp/driveway.jpg")
    chat_log = ChatLog(hass=hass, conversation_id="att-cc-list-content")
    chat_log.llm_api = _mock_llm_api(hass, tool)
    chat_log.async_add_user_content(
        conversation.UserContent(content="How many cars?", attachments=[image])
    )

    await entity._async_handle_chat_log(  # noqa: SLF001
        chat_log,
        model="grok-4.3-latest",
        options={CONF_CHAT_MODEL: "grok-4.3-latest", CONF_FALLBACK_MODEL: ""},
        messages=[
            {"role": "system", "content": "You are helpful."},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "How many cars?"},
                    {"type": "text", "text": "(from driveway camera)"},
                ],
            },
        ],
        agent_id=entity.entity_id,
        service="ai_task",
        fallback_model="",
    )

    assert tool.calls == [{"action": "status"}]
    assert mock_openai_client.chat.completions.create.await_count == 2
    for call in mock_openai_client.chat.completions.create.await_args_list:
        content = _last_user_content(call.kwargs["messages"])
        assert isinstance(content, list)
        assert _count_image_url_parts(call.kwargs["messages"]) == 1
        text_parts = [
            part.get("text")
            for part in content
            if isinstance(part, dict) and part.get("type") == "text"
        ]
        assert "How many cars?" in text_parts
        assert "(from driveway camera)" in text_parts


async def test_responses_document_attachment_survives_tool_rounds(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_openai_client: MagicMock,
    tmp_path: Path,
) -> None:
    """Responses file attachment is on the first round; follow-up chains (#84)."""
    tool = _RecordingTool()
    entity = _conversation_entity(hass, mock_config_entry)
    pdf_path = tmp_path / "report.pdf"
    pdf_path.write_bytes(b"%PDF-1.4\n%attachment-tool-round")

    mock_openai_client.files.create = AsyncMock(
        return_value=MagicMock(id="file_att_tool_1", bytes=pdf_path.stat().st_size)
    )
    mock_openai_client.files.delete = AsyncMock()
    mock_openai_client.responses.create = AsyncMock(
        side_effect=[
            _responses_like(
                "Checking the light…",
                function_calls=[
                    {
                        "call_id": "call_1",
                        "name": "test_light",
                        "arguments": '{"action":"status"}',
                    }
                ],
                response_id="resp_att_1",
            ),
            _responses_like("PDF says two cars.", response_id="resp_att_2"),
        ]
    )
    mock_openai_client.chat.completions.create = AsyncMock(
        side_effect=AssertionError("document turns must use Responses")
    )

    attachment = MagicMock()
    attachment.mime_type = "application/pdf"
    attachment.path = pdf_path
    chat_log = ChatLog(hass=hass, conversation_id="att-responses-doc")
    chat_log.llm_api = _mock_llm_api(hass, tool)
    chat_log.async_add_user_content(
        conversation.UserContent(content="Summarize", attachments=[attachment])
    )

    await entity._async_handle_chat_log(  # noqa: SLF001
        chat_log,
        model="grok-4.3-latest",
        options={CONF_CHAT_MODEL: "grok-4.3-latest", CONF_FALLBACK_MODEL: ""},
        messages=[
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "Summarize"},
        ],
        agent_id=entity.entity_id,
        service="conversation",
        fallback_model="",
    )

    assert tool.calls == [{"action": "status"}]
    assert mock_openai_client.responses.create.await_count == 2
    first = mock_openai_client.responses.create.await_args_list[0].kwargs
    second = mock_openai_client.responses.create.await_args_list[1].kwargs
    assert _input_file_ids(first["input"]) == ["file_att_tool_1"]
    # Follow-up keeps the uploaded file via previous_response_id chaining.
    assert second.get("previous_response_id") == "resp_att_1"
    assert len(second["input"]) == 1
    assert second["input"][0]["type"] == "function_call_output"
    assert second["input"][0]["call_id"] == "call_1"


async def test_responses_document_idless_replay_keeps_file(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_openai_client: MagicMock,
    tmp_path: Path,
) -> None:
    """When Responses omits id, the replayed input still includes the file (#84)."""
    tool = _RecordingTool()
    entity = _conversation_entity(hass, mock_config_entry)
    pdf_path = tmp_path / "replay.pdf"
    pdf_path.write_bytes(b"%PDF-1.4\n%replay")

    mock_openai_client.files.create = AsyncMock(
        return_value=MagicMock(id="file_att_replay", bytes=pdf_path.stat().st_size)
    )
    mock_openai_client.files.delete = AsyncMock()

    first = _responses_like(
        function_calls=[
            {
                "call_id": "call_1",
                "name": "test_light",
                "arguments": '{"action":"status"}',
            }
        ],
        response_id="resp_missing",
    )
    # Provider omitted id — force the id-less replay branch.
    first.id = None
    mock_openai_client.responses.create = AsyncMock(
        side_effect=[
            first,
            _responses_like("Done.", response_id="resp_replay_final"),
        ]
    )
    mock_openai_client.chat.completions.create = AsyncMock(
        side_effect=AssertionError("document turns must use Responses")
    )

    attachment = MagicMock()
    attachment.mime_type = "application/pdf"
    attachment.path = pdf_path
    chat_log = ChatLog(hass=hass, conversation_id="att-responses-replay")
    chat_log.llm_api = _mock_llm_api(hass, tool)
    chat_log.async_add_user_content(
        conversation.UserContent(content="Summarize", attachments=[attachment])
    )

    await entity._async_handle_chat_log(  # noqa: SLF001
        chat_log,
        model="grok-4.3-latest",
        options={CONF_CHAT_MODEL: "grok-4.3-latest", CONF_FALLBACK_MODEL: ""},
        messages=[
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "Summarize"},
        ],
        agent_id=entity.entity_id,
        service="conversation",
        fallback_model="",
    )

    assert tool.calls == [{"action": "status"}]
    assert mock_openai_client.responses.create.await_count == 2
    follow = mock_openai_client.responses.create.await_args_list[1].kwargs
    assert follow.get("previous_response_id") is None
    assert "file_att_replay" in _input_file_ids(follow["input"])


async def test_structured_chat_completions_image_keeps_format_and_attachment(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_openai_client: MagicMock,
    ai_task_entity_id: str,
) -> None:
    """Structured Chat Completions + image keeps response_format and image (#83+#84)."""
    tool = _RecordingTool()
    entity = _ai_task_entity(hass, ai_task_entity_id)
    _fake_image_prepare(entity)

    mock_openai_client.chat.completions.create = AsyncMock(
        side_effect=[
            _completion_response(
                "checking",
                tool_calls=[_tool_call("test_light", '{"action":"status"}')],
            ),
            _completion_response('{"cars": 2, "notes": null}'),
        ]
    )
    mock_openai_client.responses.create = AsyncMock(
        side_effect=AssertionError("image-free-of-docs structured path uses Chat Completions")
    )

    image = MagicMock()
    image.mime_type = "image/jpeg"
    image.path = Path("/tmp/driveway.jpg")
    chat_log = ChatLog(hass=hass, conversation_id="att-struct-cc")
    chat_log.llm_api = _mock_llm_api(hass, tool)
    chat_log.async_add_user_content(
        conversation.UserContent(content="How many cars?", attachments=[image])
    )

    await entity._async_handle_chat_log(  # noqa: SLF001
        chat_log,
        structure=_structure_schema(
            {
                vol.Required("cars"): selector.selector({"number": {}}),
                vol.Optional("notes"): selector.selector({"text": {}}),
            }
        ),
        structure_name="Driveway check",
        model="grok-4.3-latest",
        options={CONF_CHAT_MODEL: "grok-4.3-latest", CONF_FALLBACK_MODEL: ""},
        messages=[
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "How many cars?"},
        ],
        agent_id=entity.entity_id,
        service="ai_task",
        fallback_model="",
    )

    assert tool.calls == [{"action": "status"}]
    assert mock_openai_client.chat.completions.create.await_count == 2
    for call in mock_openai_client.chat.completions.create.await_args_list:
        assert _count_image_url_parts(call.kwargs["messages"]) == 1
        rf = call.kwargs.get("response_format")
        assert rf is not None
        assert rf["type"] == "json_schema"
        assert rf["json_schema"]["name"] == "driveway_check"


async def test_structured_responses_document_keeps_format_and_file(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_openai_client: MagicMock,
    ai_task_entity_id: str,
    tmp_path: Path,
) -> None:
    """Structured Responses + document keeps text.format and chains the file (#83+#84)."""
    tool = _RecordingTool()
    entity = _ai_task_entity(hass, ai_task_entity_id)
    pdf_path = tmp_path / "struct.pdf"
    pdf_path.write_bytes(b"%PDF-1.4\n%struct-att")

    mock_openai_client.files.create = AsyncMock(
        return_value=MagicMock(id="file_struct_att", bytes=pdf_path.stat().st_size)
    )
    mock_openai_client.files.delete = AsyncMock()
    mock_openai_client.responses.create = AsyncMock(
        side_effect=[
            _responses_like(
                function_calls=[
                    {
                        "call_id": "call_1",
                        "name": "test_light",
                        "arguments": '{"action":"status"}',
                    }
                ],
                response_id="resp_struct_att_1",
            ),
            _responses_like(
                '{"cars": 1, "notes": null}',
                response_id="resp_struct_att_2",
            ),
        ]
    )
    mock_openai_client.chat.completions.create = AsyncMock(
        side_effect=AssertionError("document turns must use Responses")
    )

    attachment = MagicMock()
    attachment.mime_type = "application/pdf"
    attachment.path = pdf_path
    chat_log = ChatLog(hass=hass, conversation_id="att-struct-responses")
    chat_log.llm_api = _mock_llm_api(hass, tool)
    chat_log.async_add_user_content(
        conversation.UserContent(content="How many cars?", attachments=[attachment])
    )

    await entity._async_handle_chat_log(  # noqa: SLF001
        chat_log,
        structure=_structure_schema(
            {
                vol.Required("cars"): selector.selector({"number": {}}),
                vol.Optional("notes"): selector.selector({"text": {}}),
            }
        ),
        structure_name="Driveway check",
        model="grok-4.3-latest",
        options={CONF_CHAT_MODEL: "grok-4.3-latest", CONF_FALLBACK_MODEL: ""},
        messages=[
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "How many cars?"},
        ],
        agent_id=entity.entity_id,
        service="ai_task",
        fallback_model="",
    )

    assert tool.calls == [{"action": "status"}]
    assert mock_openai_client.responses.create.await_count == 2
    first = mock_openai_client.responses.create.await_args_list[0].kwargs
    second = mock_openai_client.responses.create.await_args_list[1].kwargs
    assert _input_file_ids(first["input"]) == ["file_struct_att"]
    assert second.get("previous_response_id") == "resp_struct_att_1"
    for call in mock_openai_client.responses.create.await_args_list:
        _assert_responses_text_format(call.kwargs, name="driveway_check")


async def test_fallback_after_readonly_tool_keeps_image(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_openai_client: MagicMock,
) -> None:
    """Fallback after a read-only tool still sends the user-turn image (#82+#84)."""
    tool = _ReadOnlyRecordingTool()
    entity = _conversation_entity(hass, mock_config_entry)
    _fake_image_prepare(entity)

    mock_openai_client.chat.completions.create = _streaming_create_mock(
        [
            _completion_response(
                tool_calls=[_tool_call("GetLiveContext", "{}")]
            ),
            openai.APIError(
                message="boom after read-only tool",
                request=MagicMock(),
                body=None,
            ),
            _completion_response("Fallback saw the image."),
        ]
    )

    image = MagicMock()
    image.mime_type = "image/jpeg"
    image.path = Path("/tmp/driveway.jpg")
    chat_log = ChatLog(hass=hass, conversation_id="att-fallback-image")
    chat_log.llm_api = _mock_llm_api(hass, tool)
    chat_log.async_add_user_content(
        conversation.UserContent(content="What is on?", attachments=[image])
    )

    await entity._async_handle_chat_log(  # noqa: SLF001
        chat_log,
        model="grok-4.3-latest",
        options={
            CONF_CHAT_MODEL: "grok-4.3-latest",
            CONF_FALLBACK_MODEL: "grok-4.6",
        },
        messages=[
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "What is on?"},
        ],
        agent_id=entity.entity_id,
        service="conversation",
        fallback_model="grok-4.6",
    )

    assert tool.calls == [{}]
    models = [
        call.kwargs["model"]
        for call in mock_openai_client.chat.completions.create.await_args_list
    ]
    assert models == ["grok-4.3-latest", "grok-4.3-latest", "grok-4.6"]
    for call in mock_openai_client.chat.completions.create.await_args_list:
        assert _count_image_url_parts(call.kwargs["messages"]) == 1
    assert any(
        isinstance(c, conversation.AssistantContent)
        and c.content == "Fallback saw the image."
        for c in chat_log.content
    )
