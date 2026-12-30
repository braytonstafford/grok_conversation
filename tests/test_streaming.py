"""Tests for Assist streaming responses (1.12.0 item 2)."""

from __future__ import annotations

import json
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import openai
import pytest
import voluptuous as vol
from homeassistant.components import conversation
from homeassistant.components.conversation.chat_log import ChatLog
from homeassistant.core import HomeAssistant
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers import llm, selector
from ha_testing import MockConfigEntry

from custom_components.grok_conversation.api_helpers import (
    async_chat_completion,
    async_chat_completion_stream,
)
from custom_components.grok_conversation.const import (
    CONF_CHAT_MODEL,
    CONF_FALLBACK_MODEL,
    DOMAIN,
)
from custom_components.grok_conversation.entity import (
    ChatCompletionStreamState,
    transform_chat_completion_stream,
)
from custom_components.grok_conversation.exceptions import TokenLengthExceededError

from test_ai_task import _structure_schema
from test_conversation import (
    ClosableStream,
    _ReadOnlyRecordingTool,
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


def _httpx_mod():
    """Return httpx or httpx2 (openai 2.x vs 3.x), or None."""
    import importlib

    for name in ("httpx", "httpx2"):
        try:
            return importlib.import_module(name)
        except ImportError:
            continue
    return None


def _httpx_read_timeout():
    mod = _httpx_mod()
    if mod is None:
        pytest.skip("httpx not installed")
    req = mod.Request("POST", "https://api.x.ai/v1/chat/completions")
    return mod.ReadTimeout("read timed out", request=req)


def _httpx_remote_disconnect():
    mod = _httpx_mod()
    if mod is None:
        pytest.skip("httpx not installed")
    req = mod.Request("POST", "https://api.x.ai/v1/chat/completions")
    return mod.RemoteProtocolError("server disconnected", request=req)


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


def _parse_tool_calls(
    tool_calls: Any,
) -> tuple[list[llm.ToolInput], dict[str, dict[str, Any]]]:
    """Parse accumulated OpenAI-style tool calls like the entity helper."""
    ha: list[llm.ToolInput] = []
    errors: dict[str, dict[str, Any]] = {}
    for tc in tool_calls:
        raw = tc.function.arguments or "{}"
        try:
            args = json.loads(raw)
        except json.JSONDecodeError as err:
            errors[tc.id] = {
                "error": f"Invalid tool arguments JSON: {err}",
                "raw_arguments": raw,
            }
            args = {}
        if not isinstance(args, dict):
            errors[tc.id] = {
                "error": "Invalid tool arguments JSON: expected object",
                "raw_arguments": raw,
            }
            args = {}
        ha.append(
            llm.ToolInput(id=tc.id, tool_name=tc.function.name, tool_args=args)
        )
    return ha, errors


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

    state = ChatCompletionStreamState()
    deltas = [
        d
        async for d in transform_chat_completion_stream(
            _stream(),
            parse_tool_calls=_parse_tool_calls,
            state=state,
        )
    ]
    assert deltas[0] == {"role": "assistant"}
    assert "tool_calls" in deltas[1]
    assert deltas[1]["tool_calls"][0].tool_name == "test_light"
    assert deltas[1]["tool_calls"][0].tool_args == {"action": "turn_on"}
    assert state.finish_reason == "tool_calls"
    assert state.usage.prompt_tokens == 3


async def test_transform_interleaved_parallel_tool_call_fragments() -> None:
    """Interleaved fragments for two tool indexes reassemble both calls."""

    async def _stream():
        # Opening metadata for both tools, then interleaved argument pieces.
        yield _chunk(
            tool_calls=[
                _tool_call_delta(
                    0, call_id="call_a", name="test_light", arguments='{"action":'
                )
            ]
        )
        yield _chunk(
            tool_calls=[
                _tool_call_delta(
                    1, call_id="call_b", name="test_light", arguments='{"action":'
                )
            ]
        )
        yield _chunk(tool_calls=[_tool_call_delta(1, arguments='"off"}')])
        yield _chunk(tool_calls=[_tool_call_delta(0, arguments='"on"}')])
        yield _chunk(finish_reason="tool_calls")

    state = ChatCompletionStreamState()
    deltas = [
        d
        async for d in transform_chat_completion_stream(
            _stream(),
            parse_tool_calls=_parse_tool_calls,
            state=state,
        )
    ]
    tool_delta = next(d for d in deltas if d.get("tool_calls"))
    by_id = {c.id: c.tool_args for c in tool_delta["tool_calls"]}
    assert by_id == {
        "call_a": {"action": "on"},
        "call_b": {"action": "off"},
    }
    assert [tc.function.arguments for tc in state.raw_tool_calls] == [
        '{"action":"on"}',
        '{"action":"off"}',
    ]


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

    state = ChatCompletionStreamState()
    deltas = [
        d
        async for d in transform_chat_completion_stream(
            _stream(),
            parse_tool_calls=_parse_tool_calls,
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
    streams = mock_openai_client.chat.completions.create.stream_returns
    assert streams and all(s.closed for s in streams)


async def test_streaming_records_usage_and_cached_tokens(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_openai_client: MagicMock,
) -> None:
    """Streamed usage chunk (including cached tokens) reaches UsageTracker."""
    entity = _conversation_entity(hass, mock_config_entry)
    resp = _completion_response("Cached reply.")
    resp.usage.prompt_tokens = 40
    resp.usage.completion_tokens = 6
    resp.usage.prompt_tokens_details = MagicMock(cached_tokens=14)
    mock_openai_client.chat.completions.create = _streaming_create_mock([resp])

    tracker = hass.data[DOMAIN][mock_config_entry.entry_id]["usage"]
    before_prompt = tracker.snapshot.prompt_tokens
    before_cached = tracker.snapshot.cached_tokens

    chat_log = ChatLog(hass=hass, conversation_id="conv-stream-usage")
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

    assert tracker.snapshot.prompt_tokens == before_prompt + 40
    assert tracker.snapshot.completion_tokens >= 6
    assert tracker.snapshot.cached_tokens == before_cached + 14
    assert mock_openai_client.chat.completions.create.stream_returns[0].closed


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


async def _mid_stream_error_agen(fail_after: int = 2):
    """Yield a few content chunks then raise an APIError mid-stream."""
    yield _chunk(content="Partial ")
    if fail_after > 1:
        yield _chunk(content="text before boom.")
    raise openai.APIError(
        message="mid-stream failure",
        request=MagicMock(),
        body=None,
    )


async def test_mid_stream_error_closes_and_raises(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_openai_client: MagicMock,
) -> None:
    """Error after chunks: stream is closed and surfaces as HomeAssistantError."""
    entity = _conversation_entity(hass, mock_config_entry)
    failing = ClosableStream(_mid_stream_error_agen())
    mock_openai_client.chat.completions.create = _streaming_create_mock([failing])

    chat_log = ChatLog(hass=hass, conversation_id="conv-midstream-err")
    chat_log.async_add_user_content(conversation.UserContent(content="Hi"))

    with pytest.raises(HomeAssistantError, match="Error talking to xAI"):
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

    assert failing.closed
    assert failing.close_calls >= 1
    # Partial assistant content must not remain (checkpoint rollback).
    assert not any(
        isinstance(c, conversation.AssistantContent) for c in chat_log.content
    )


async def test_mid_stream_error_falls_back_and_closes(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_openai_client: MagicMock,
) -> None:
    """Mid-stream primary failure rolls back partial content and uses fallback."""
    entity = _conversation_entity(hass, mock_config_entry)
    failing = ClosableStream(_mid_stream_error_agen())
    mock_openai_client.chat.completions.create = _streaming_create_mock(
        [failing, _completion_response("Fallback after stream error.")]
    )

    chat_log = ChatLog(hass=hass, conversation_id="conv-midstream-fb")
    chat_log.async_add_user_content(conversation.UserContent(content="Hi"))
    await entity._async_handle_chat_log(  # noqa: SLF001
        chat_log,
        model="grok-4.3-latest",
        options={
            CONF_CHAT_MODEL: "grok-4.3-latest",
            CONF_FALLBACK_MODEL: "grok-4.6",
        },
        messages=[
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "Hi"},
        ],
        agent_id=entity.entity_id,
        service="conversation",
        fallback_model="grok-4.6",
    )

    assert failing.closed
    assert any(
        isinstance(c, conversation.AssistantContent)
        and c.content == "Fallback after stream error."
        for c in chat_log.content
    )
    # No leftover partial from the failed primary stream.
    assert not any(
        isinstance(c, conversation.AssistantContent)
        and c.content
        and "Partial" in (c.content or "")
        for c in chat_log.content
    )
    streams = mock_openai_client.chat.completions.create.stream_returns
    assert len(streams) == 2
    assert all(s.closed for s in streams)
    models = [
        c.kwargs["model"]
        for c in mock_openai_client.chat.completions.create.await_args_list
    ]
    assert models == ["grok-4.3-latest", "grok-4.6"]


async def test_mid_stream_httpx_timeout_falls_back_before_tools(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_openai_client: MagicMock,
) -> None:
    """Raw mid-stream httpx ReadTimeout remaps and falls back (MF1 / AC-1)."""
    entity = _conversation_entity(hass, mock_config_entry)

    async def _timeout_agen():
        yield _chunk(content="Partial ")
        raise _httpx_read_timeout()

    failing = ClosableStream(_timeout_agen())
    mock_openai_client.chat.completions.create = _streaming_create_mock(
        [failing, _completion_response("Fallback after httpx timeout.")]
    )

    chat_log = ChatLog(hass=hass, conversation_id="conv-httpx-timeout-fb")
    chat_log.async_add_user_content(conversation.UserContent(content="Hi"))
    await entity._async_handle_chat_log(  # noqa: SLF001
        chat_log,
        model="grok-4.3-latest",
        options={
            CONF_CHAT_MODEL: "grok-4.3-latest",
            CONF_FALLBACK_MODEL: "grok-4.6",
        },
        messages=[
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "Hi"},
        ],
        agent_id=entity.entity_id,
        service="conversation",
        fallback_model="grok-4.6",
    )

    assert failing.closed
    models = [
        c.kwargs["model"]
        for c in mock_openai_client.chat.completions.create.await_args_list
    ]
    assert models == ["grok-4.3-latest", "grok-4.6"]
    assert any(
        isinstance(c, conversation.AssistantContent)
        and c.content == "Fallback after httpx timeout."
        for c in chat_log.content
    )


async def test_mid_stream_httpx_disconnect_falls_back_after_readonly(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_openai_client: MagicMock,
) -> None:
    """Mid-stream disconnect after a read-only tool still falls back (MF1)."""
    tool = _ReadOnlyRecordingTool()
    entity = _conversation_entity(hass, mock_config_entry)

    async def _disconnect_agen():
        yield _chunk(content="More ")
        raise _httpx_remote_disconnect()

    failing = ClosableStream(_disconnect_agen())
    mock_openai_client.chat.completions.create = _streaming_create_mock(
        [
            _completion_response(
                tool_calls=[_tool_call("GetLiveContext", "{}")]
            ),
            failing,
            _completion_response("Fallback after disconnect."),
        ]
    )

    chat_log = ChatLog(hass=hass, conversation_id="conv-httpx-disconnect-ro")
    chat_log.llm_api = _mock_llm_api(hass, tool)
    chat_log.async_add_user_content(
        conversation.UserContent(content="What is on?")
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
    assert failing.closed
    models = [
        c.kwargs["model"]
        for c in mock_openai_client.chat.completions.create.await_args_list
    ]
    assert models == ["grok-4.3-latest", "grok-4.3-latest", "grok-4.6"]
    fallback_kwargs = mock_openai_client.chat.completions.create.await_args_list[2].kwargs
    assert [m.get("role") for m in fallback_kwargs["messages"]] == ["system", "user"]


async def test_mid_stream_httpx_timeout_blocked_after_write(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_openai_client: MagicMock,
) -> None:
    """Mid-stream httpx timeout after a write does not fall back (MF1 + #82)."""
    tool = _RecordingTool()
    entity = _conversation_entity(hass, mock_config_entry)

    async def _timeout_agen():
        yield _chunk(content="Partial ")
        raise _httpx_read_timeout()

    failing = ClosableStream(_timeout_agen())
    mock_openai_client.chat.completions.create = _streaming_create_mock(
        [
            _completion_response(
                tool_calls=[_tool_call("test_light", '{"action":"turn_on"}')]
            ),
            failing,
            _completion_response("Should not reach fallback."),
        ]
    )

    chat_log = ChatLog(hass=hass, conversation_id="conv-httpx-timeout-write")
    chat_log.llm_api = _mock_llm_api(hass, tool)
    chat_log.async_add_user_content(
        conversation.UserContent(content="Turn on the light")
    )

    with pytest.raises(
        HomeAssistantError, match="device actions may already have run"
    ):
        await entity._async_handle_chat_log(  # noqa: SLF001
            chat_log,
            model="grok-4.3-latest",
            options={
                CONF_CHAT_MODEL: "grok-4.3-latest",
                CONF_FALLBACK_MODEL: "grok-4.6",
            },
            messages=[
                {"role": "system", "content": "You are helpful."},
                {"role": "user", "content": "Turn on the light"},
            ],
            agent_id=entity.entity_id,
            service="conversation",
            fallback_model="grok-4.6",
        )

    assert tool.calls == [{"action": "turn_on"}]
    assert failing.closed
    assert mock_openai_client.chat.completions.create.await_count == 2
    assert any(
        isinstance(c, conversation.ToolResultContent)
        and getattr(c, "tool_name", None) == "test_light"
        for c in chat_log.content
    )


async def test_streaming_interleaved_parallel_tool_calls_execute(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_openai_client: MagicMock,
) -> None:
    """Interleaved dual tool-call fragments both execute; stream is closed."""
    tool = _RecordingTool()
    entity = _conversation_entity(hass, mock_config_entry)

    async def _interleaved_agen():
        yield _chunk(
            tool_calls=[
                _tool_call_delta(
                    0,
                    call_id="call_a",
                    name="test_light",
                    arguments='{"action":',
                )
            ]
        )
        yield _chunk(
            tool_calls=[
                _tool_call_delta(
                    1,
                    call_id="call_b",
                    name="test_light",
                    arguments='{"action":',
                )
            ]
        )
        yield _chunk(tool_calls=[_tool_call_delta(1, arguments='"off"}')])
        yield _chunk(tool_calls=[_tool_call_delta(0, arguments='"on"}')])
        yield _chunk(finish_reason="tool_calls")
        usage = MagicMock()
        usage.prompt_tokens = 9
        usage.completion_tokens = 4
        usage.prompt_tokens_details = MagicMock(cached_tokens=2)
        yield _chunk(usage=usage)

    interleaved = ClosableStream(_interleaved_agen())
    mock_openai_client.chat.completions.create = _streaming_create_mock(
        [interleaved, _completion_response("Both tools done.")]
    )

    chat_log = ChatLog(hass=hass, conversation_id="conv-interleaved-tools")
    chat_log.llm_api = _mock_llm_api(hass, tool)
    chat_log.async_add_user_content(
        conversation.UserContent(content="Toggle two lights")
    )
    await entity._async_handle_chat_log(  # noqa: SLF001
        chat_log,
        model="grok-4.3-latest",
        options={CONF_CHAT_MODEL: "grok-4.3-latest", CONF_FALLBACK_MODEL: ""},
        messages=[
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "Toggle two lights"},
        ],
        agent_id=entity.entity_id,
        service="conversation",
        fallback_model="",
    )

    assert tool.calls == [{"action": "on"}, {"action": "off"}]
    assert interleaved.closed
    # Follow-up request keeps original argument strings from the stream.
    second_kwargs = mock_openai_client.chat.completions.create.await_args_list[1].kwargs
    assistant_msgs = [
        m for m in second_kwargs["messages"] if m.get("role") == "assistant"
    ]
    assert assistant_msgs
    assert [tc["function"]["arguments"] for tc in assistant_msgs[0]["tool_calls"]] == [
        '{"action":"on"}',
        '{"action":"off"}',
    ]
    streams = mock_openai_client.chat.completions.create.stream_returns
    assert all(s.closed for s in streams)


async def test_streaming_keeps_response_format_after_tool_call(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_openai_client: MagicMock,
) -> None:
    """Streaming Chat Completions keeps response_format after tool rounds (#83)."""
    tool = _RecordingTool()
    entity = _conversation_entity(hass, mock_config_entry)

    mock_openai_client.chat.completions.create = _streaming_create_mock(
        [
            _completion_response(
                tool_calls=[_tool_call("test_light", '{"action":"turn_on"}')]
            ),
            _completion_response('{"cars": 3, "notes": "driveway"}'),
        ]
    )

    chat_log = ChatLog(hass=hass, conversation_id="conv-stream-struct")
    chat_log.llm_api = _mock_llm_api(hass, tool)
    chat_log.async_add_user_content(
        conversation.UserContent(content="How many cars?")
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
        service="conversation",
        fallback_model="",
    )

    assert tool.calls == [{"action": "turn_on"}]
    assert mock_openai_client.chat.completions.create.await_count == 2
    for call in mock_openai_client.chat.completions.create.await_args_list:
        assert call.kwargs.get("stream") is True
        rf = call.kwargs.get("response_format")
        assert rf is not None
        assert rf["type"] == "json_schema"
        assert rf["json_schema"]["name"] == "driveway_check"
        assert rf["json_schema"]["strict"] is True
    assert mock_openai_client.chat.completions.create.await_args_list[1].kwargs.get(
        "tools"
    ) is None
    streams = mock_openai_client.chat.completions.create.stream_returns
    assert all(s.closed for s in streams)
