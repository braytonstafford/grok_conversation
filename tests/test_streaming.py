"""Tests for Assist streaming responses (1.12.0 item 2)."""

from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from homeassistant.components import conversation
from homeassistant.components.conversation.chat_log import ChatLog
from homeassistant.core import HomeAssistant
from homeassistant.helpers import llm
from pytest_homeassistant_custom_component.common import MockConfigEntry

from custom_components.grok_conversation.api_helpers import (
    async_chat_completion,
    async_chat_completion_stream,
)
from custom_components.grok_conversation.const import (
    CONF_CHAT_MODEL,
    CONF_FALLBACK_MODEL,
)
from custom_components.grok_conversation.entity import (
    ChatCompletionStreamState,
    transform_chat_completion_stream,
)
from custom_components.grok_conversation.exceptions import TokenLengthExceededError

from test_conversation import (
    _RecordingTool,
    _chunk,
    _completion_response,
    _conversation_entity,
    _mock_llm_api,
    _streaming_create_mock,
    _tool_call,
    _tool_call_delta,
)

ToolResult = getattr(llm, "ToolResult", None)


@pytest.mark.asyncio
async def test_chat_completion_stream_sets_stream_options() -> None:
    """Streaming helper sets stream=True and asks for usage on the final chunk."""
    client = MagicMock()
    client.chat.completions.create = AsyncMock(return_value=MagicMock())

    await async_chat_completion_stream(
        client,
        model="grok-4.3",
        messages=[{"role": "user", "content": "hi"}],
        prompt_cache_key="ha-conv-stream",
        tools=[{"type": "function", "function": {"name": "t", "parameters": {}}}],
    )
    kwargs = client.chat.completions.create.await_args.kwargs
    assert kwargs["stream"] is True
    assert kwargs["stream_options"] == {"include_usage": True}
    assert kwargs["extra_body"]["prompt_cache_key"] == "ha-conv-stream"
    assert kwargs["tools"]


@pytest.mark.asyncio
async def test_non_stream_helper_unchanged() -> None:
    """Non-streaming helper keeps stream=False and omits stream_options."""
    client = MagicMock()
    client.chat.completions.create = AsyncMock(return_value=MagicMock())

    await async_chat_completion(
        client,
        model="grok-4.3",
        messages=[{"role": "user", "content": "hi"}],
        user="old-conv",
    )
    kwargs = client.chat.completions.create.await_args.kwargs
    assert kwargs["stream"] is False
    assert "stream_options" not in kwargs
    assert kwargs["extra_body"]["prompt_cache_key"] == "old-conv"


async def test_transform_accumulates_fragmented_tool_arguments() -> None:
    """Tool-call argument fragments across chunks become one ToolInput."""

    async def _stream():
        yield _chunk(
            tool_calls=[
                _tool_call_delta(
                    0,
                    call_id="call_abc",
                    name="test_light",
                    arguments='{"action":',
                )
            ]
        )
        yield _chunk(tool_calls=[_tool_call_delta(0, arguments='"turn_on"}')])
        yield _chunk(finish_reason="tool_calls")
        usage = MagicMock()
        usage.prompt_tokens = 3
        usage.completion_tokens = 2
        yield _chunk(usage=usage)

    def _parse(tool_calls: Any) -> tuple[list[llm.ToolInput], dict[str, dict]]:
        ha: list[llm.ToolInput] = []
        for tc in tool_calls:
            import json

            ha.append(
                llm.ToolInput(
                    id=tc.id,
                    tool_name=tc.function.name,
                    tool_args=json.loads(tc.function.arguments),
                )
            )
        return ha, {}

    state = ChatCompletionStreamState()
    deltas = [
        d
        async for d in transform_chat_completion_stream(
            _stream(),
            parse_tool_calls=_parse,
            state=state,
        )
    ]
    assert deltas[0] == {"role": "assistant"}
    assert "tool_calls" in deltas[1]
    assert deltas[1]["tool_calls"][0].tool_name == "test_light"
    assert deltas[1]["tool_calls"][0].tool_args == {"action": "turn_on"}
    assert state.finish_reason == "tool_calls"
    assert state.usage.prompt_tokens == 3


async def test_transform_parse_error_yields_external_tool_result() -> None:
    """Malformed JSON is external + synthetic tool_result (not executed)."""

    async def _stream():
        yield _chunk(
            tool_calls=[
                _tool_call_delta(
                    0,
                    call_id="call_bad",
                    name="test_light",
                    arguments="{not-json",
                )
            ]
        )
        yield _chunk(finish_reason="tool_calls")

    def _parse(tool_calls: Any) -> tuple[list[llm.ToolInput], dict[str, dict]]:
        ha: list[llm.ToolInput] = []
        errors: dict[str, dict] = {}
        for tc in tool_calls:
            errors[tc.id] = {
                "error": "Invalid tool arguments JSON: Expecting property name",
                "raw_arguments": tc.function.arguments,
            }
            ha.append(
                llm.ToolInput(
                    id=tc.id,
                    tool_name=tc.function.name,
                    tool_args={},
                )
            )
        return ha, errors

    state = ChatCompletionStreamState()
    deltas = [
        d
        async for d in transform_chat_completion_stream(
            _stream(),
            parse_tool_calls=_parse,
            state=state,
        )
    ]
    tool_delta = next(d for d in deltas if d.get("tool_calls"))
    assert tool_delta["tool_calls"][0].external is True
    result_delta = next(d for d in deltas if d.get("role") == "tool_result")
    assert result_delta["tool_call_id"] == "call_bad"
    if ToolResult is not None:
        assert isinstance(result_delta["result"], ToolResult)
        assert result_delta["result"].error is True
    else:
        assert "Invalid tool arguments JSON" in result_delta["tool_result"]["error"]


async def test_conversation_entity_advertises_streaming(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
) -> None:
    """Conversation entity opts into HA Assist streaming."""
    entity = _conversation_entity(hass, mock_config_entry)
    assert getattr(entity, "supports_streaming", False) is True


async def test_streaming_content_deltas_reach_listener(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_openai_client: MagicMock,
) -> None:
    """Content token deltas are forwarded through the chat-log delta listener."""
    entity = _conversation_entity(hass, mock_config_entry)
    mock_openai_client.chat.completions.create = _streaming_create_mock(
        [_completion_response("Hello world from Grok.")]
    )

    seen: list[dict[str, Any]] = []

    def _listener(chat_log: ChatLog, delta: dict[str, Any]) -> None:
        seen.append(dict(delta))

    chat_log = ChatLog(hass=hass, conversation_id="conv-stream-text")
    chat_log.delta_listener = _listener
    chat_log.async_add_user_content(conversation.UserContent(content="Hi"))

    await entity._async_handle_chat_log(  # noqa: SLF001
        chat_log,
        model="grok-4.3-latest",
        options={CONF_CHAT_MODEL: "grok-4.3-latest", CONF_FALLBACK_MODEL: ""},
        messages=[
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "Hi"},
        ],
        agent_id=entity.entity_id,
        service="conversation",
        fallback_model="",
    )

    content_bits = "".join(
        d["content"] for d in seen if isinstance(d.get("content"), str)
    )
    assert content_bits == "Hello world from Grok."
    assert any(
        isinstance(c, conversation.AssistantContent)
        and c.content == "Hello world from Grok."
        for c in chat_log.content
    )
    create_kwargs = mock_openai_client.chat.completions.create.await_args.kwargs
    assert create_kwargs["stream"] is True
    assert create_kwargs["stream_options"] == {"include_usage": True}


async def test_streaming_tool_loop_and_length_finish(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_openai_client: MagicMock,
) -> None:
    """Streaming tool loop executes tools; finish_reason=length still raises."""
    tool = _RecordingTool()
    entity = _conversation_entity(hass, mock_config_entry)

    length_resp = _completion_response("truncated...")
    length_resp.choices[0].finish_reason = "length"

    mock_openai_client.chat.completions.create = _streaming_create_mock(
        [
            _completion_response(
                tool_calls=[_tool_call("test_light", '{"action":"dim"}')]
            ),
            length_resp,
        ]
    )

    chat_log = ChatLog(hass=hass, conversation_id="conv-stream-tools")
    chat_log.llm_api = _mock_llm_api(hass, tool)
    chat_log.async_add_user_content(conversation.UserContent(content="Dim light"))

    with pytest.raises(TokenLengthExceededError):
        await entity._async_handle_chat_log(  # noqa: SLF001
            chat_log,
            model="grok-4.3-latest",
            options={
                CONF_CHAT_MODEL: "grok-4.3-latest",
                CONF_FALLBACK_MODEL: "",
                "max_tokens": 16,
            },
            messages=[
                {"role": "system", "content": "You are helpful."},
                {"role": "user", "content": "Dim light"},
            ],
            agent_id=entity.entity_id,
            service="conversation",
            fallback_model="",
        )

    assert tool.calls == [{"action": "dim"}]
    assert mock_openai_client.chat.completions.create.await_count == 2


async def test_ai_task_keeps_non_streaming_path(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_openai_client: MagicMock,
) -> None:
    """AI Task service=ai_task must not enable Assist streaming."""
    from homeassistant.components.ai_task.const import DATA_COMPONENT
    from homeassistant.helpers import entity_registry as er

    registry = er.async_get(hass)
    ai_entity_id = next(
        e.entity_id
        for e in registry.entities.values()
        if e.config_entry_id == mock_config_entry.entry_id and e.domain == "ai_task"
    )
    entity = hass.data[DATA_COMPONENT].get_entity(ai_entity_id)
    assert entity is not None
    assert getattr(entity, "supports_streaming", False) is False

    mock_openai_client.chat.completions.create = AsyncMock(
        return_value=_completion_response('{"answer":"ok"}')
    )

    chat_log = ChatLog(hass=hass, conversation_id="ai-task-nostream")
    chat_log.async_add_user_content(
        conversation.UserContent(content="Summarize")
    )
    await entity._async_handle_chat_log(  # noqa: SLF001
        chat_log,
        model="grok-4.3-latest",
        options={CONF_CHAT_MODEL: "grok-4.3-latest"},
        messages=[
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "Summarize"},
        ],
        agent_id=entity.entity_id,
        service="ai_task",
        fallback_model="",
    )

    kwargs = mock_openai_client.chat.completions.create.await_args.kwargs
    assert kwargs.get("stream") is False
    assert "stream_options" not in kwargs


async def test_streaming_disabled_without_supports_streaming(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_openai_client: MagicMock,
) -> None:
    """Old-config / non-streaming entities keep the classic completion path."""
    entity = _conversation_entity(hass, mock_config_entry)
    # Simulate a core/entity that does not advertise streaming.
    object.__setattr__(entity, "_attr_supports_streaming", False)

    mock_openai_client.chat.completions.create = AsyncMock(
        return_value=_completion_response("Non-stream reply.")
    )

    chat_log = ChatLog(hass=hass, conversation_id="conv-old-nostream")
    chat_log.async_add_user_content(conversation.UserContent(content="Hi"))
    await entity._async_handle_chat_log(  # noqa: SLF001
        chat_log,
        model="grok-4.3-latest",
        options={CONF_CHAT_MODEL: "grok-4.3-latest", CONF_FALLBACK_MODEL: ""},
        messages=[
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "Hi"},
        ],
        agent_id=entity.entity_id,
        service="conversation",
        fallback_model="",
    )

    kwargs = mock_openai_client.chat.completions.create.await_args.kwargs
    assert kwargs.get("stream") is False
    assert any(
        isinstance(c, conversation.AssistantContent)
        and c.content == "Non-stream reply."
        for c in chat_log.content
    )
