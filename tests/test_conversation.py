"""Conversation regression tests for the shared LLM tool loop (#34)."""

from __future__ import annotations

import importlib
import logging
from collections.abc import Sequence
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import openai
import pytest
import voluptuous as vol
from homeassistant.components import conversation
from homeassistant.components.conversation.chat_log import ChatLog
from homeassistant.const import CONF_LLM_HASS_API
from homeassistant.core import Context, HomeAssistant
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers import llm
from ha_testing import MockConfigEntry

from custom_components.grok_conversation.const import (
    CONF_CHAT_MODEL,
    CONF_CUSTOM_TOOLS,
    CONF_FALLBACK_MODEL,
    CONF_INTERACTION_MODE,
    DOMAIN,
    MODE_CHAT_ONLY,
    MODE_PIPELINE,
    MODE_TOOLS,
)
from custom_components.grok_conversation.entity import (
    _SYNTHETIC_INTERRUPTED_TOOL_ERROR,
    _SYNTHETIC_INTERRUPTED_TOOL_ERROR_TEXT,
    convert_content_to_param,
)

# HA 2026.10+; absent on 2026.7–2026.9.
ToolResult = getattr(llm, "ToolResult", None)


def _completion_response(text: str = "", *, tool_calls=None, model: str | None = None):
    """Build a minimal chat.completions-like response."""
    message = MagicMock()
    message.content = text
    message.tool_calls = tool_calls
    choice = MagicMock()
    choice.message = message
    choice.finish_reason = "tool_calls" if tool_calls else "stop"
    usage = MagicMock()
    usage.prompt_tokens = 11
    usage.completion_tokens = 7
    result = MagicMock()
    result.choices = [choice]
    result.usage = usage
    result.model = model
    return result


def _tool_call(name: str, arguments: str, call_id: str = "call_1"):
    tc = MagicMock()
    tc.id = call_id
    tc.type = "function"
    tc.function = MagicMock()
    tc.function.name = name
    tc.function.arguments = arguments
    return tc


def _chunk(
    *,
    content: str | None = None,
    tool_calls=None,
    finish_reason: str | None = None,
    usage=None,
):
    """Build a minimal ChatCompletionChunk-like object."""
    delta = MagicMock()
    delta.content = content
    delta.tool_calls = tool_calls
    delta.role = "assistant" if content or tool_calls else None
    choice = MagicMock()
    choice.delta = delta
    choice.finish_reason = finish_reason
    choice.index = 0
    chunk = MagicMock()
    chunk.choices = [choice] if (content is not None or tool_calls or finish_reason) else []
    chunk.usage = usage
    return chunk


def _tool_call_delta(
    index: int,
    *,
    call_id: str | None = None,
    name: str | None = None,
    arguments: str | None = None,
):
    fn = MagicMock()
    fn.name = name
    fn.arguments = arguments
    tc = MagicMock()
    tc.index = index
    tc.id = call_id
    tc.type = "function"
    tc.function = fn
    return tc


class ClosableStream:
    """Async iterator wrapper that records ``close()`` (mirrors OpenAI AsyncStream)."""

    def __init__(self, agen: Any) -> None:
        self._agen = agen
        self.closed = False
        self.close_calls = 0

    def __aiter__(self) -> ClosableStream:
        return self

    async def __anext__(self) -> Any:
        return await self._agen.__anext__()

    async def close(self) -> None:
        self.closed = True
        self.close_calls += 1
        aclose = getattr(self._agen, "aclose", None)
        if aclose is not None:
            await aclose()

    async def __aenter__(self) -> ClosableStream:
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.close()


async def _completion_to_agen(response: Any):
    """Yield streaming chunks that reconstruct a full mock completion."""
    message = response.choices[0].message
    text = message.content or ""
    tool_calls = message.tool_calls
    if text:
        # Split into two content deltas when long enough (edge coverage).
        mid = max(1, len(text) // 2) if len(text) > 1 else len(text)
        yield _chunk(content=text[:mid])
        if mid < len(text):
            yield _chunk(content=text[mid:])
    if tool_calls:
        for index, tc in enumerate(tool_calls):
            args = tc.function.arguments or ""
            yield _chunk(
                tool_calls=[
                    _tool_call_delta(
                        index,
                        call_id=tc.id,
                        name=tc.function.name,
                        arguments=args[: max(1, len(args) // 2)] if args else "",
                    )
                ]
            )
            if args and len(args) > 1:
                yield _chunk(
                    tool_calls=[
                        _tool_call_delta(
                            index,
                            arguments=args[max(1, len(args) // 2) :],
                        )
                    ]
                )
    finish = response.choices[0].finish_reason or (
        "tool_calls" if tool_calls else "stop"
    )
    yield _chunk(finish_reason=finish)
    if response.usage is not None:
        yield _chunk(usage=response.usage)


def _completion_to_stream(response: Any) -> ClosableStream:
    """Return a closable stream reconstructing ``response``."""
    return ClosableStream(_completion_to_agen(response))


def _streaming_create_mock(sequence: Sequence[Any]) -> AsyncMock:
    """Mock create() that streams when ``stream=True`` (Assist path).

    Stream returns are ``ClosableStream`` instances collected on
    ``mock.stream_returns`` so tests can assert ``close()`` was called.
    """
    items = list(sequence)
    streams: list[ClosableStream] = []

    async def _create(**kwargs: Any) -> Any:
        item = items.pop(0)
        if isinstance(item, BaseException):
            raise item
        if kwargs.get("stream"):
            if isinstance(item, ClosableStream):
                streams.append(item)
                return item
            wrapped = _completion_to_stream(item)
            streams.append(wrapped)
            return wrapped
        return item

    mock = AsyncMock(side_effect=_create)
    mock.stream_returns = streams
    return mock


class _RecordingTool(llm.Tool):
    """Test tool that records calls."""

    name = "test_light"
    description = "Control a test light"
    parameters = vol.Schema({vol.Required("action"): str}, extra=vol.ALLOW_EXTRA)

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    async def async_call(
        self,
        hass: HomeAssistant,
        tool_input: llm.ToolInput,
        llm_context: llm.LLMContext,
    ) -> Any:
        self.calls.append(dict(tool_input.tool_args))
        data = {"ok": True, "action": tool_input.tool_args.get("action")}
        if ToolResult is not None:
            return ToolResult(data=data)
        return data


def _resolve_ha_live_context_tool_cls() -> type:
    """Return HA's GetLiveContextTool class for the running core version."""
    cls = getattr(llm, "GetLiveContextTool", None)
    if cls is not None:
        return cls
    ha_llm = importlib.import_module("homeassistant.components.homeassistant.llm")
    return ha_llm.GetLiveContextTool


def _ha_live_context_tool() -> llm.Tool:
    """Real HA GetLiveContextTool instance (read-only via isinstance)."""
    return _resolve_ha_live_context_tool_cls()()


def _ha_live_context_recording_tool() -> llm.Tool:
    """HA GetLiveContextTool that records calls for assertions."""
    base = _resolve_ha_live_context_tool_cls()

    class _RecordingHaLiveContext(base):  # type: ignore[valid-type,misc]
        def __init__(self) -> None:
            self.calls: list[dict[str, Any]] = []

        async def async_call(  # type: ignore[no-untyped-def]
            self,
            hass: HomeAssistant,
            tool_input: llm.ToolInput,
            llm_context: llm.LLMContext,
        ) -> Any:
            self.calls.append(dict(tool_input.tool_args))
            return await super().async_call(hass, tool_input, llm_context)

    return _RecordingHaLiveContext()


def _raising_ha_live_context_tool() -> llm.Tool:
    """HA GetLiveContextTool subclass that raises after dispatch."""
    base = _resolve_ha_live_context_tool_cls()

    class _RaisingHaLiveContext(base):  # type: ignore[valid-type,misc]
        async def async_call(  # type: ignore[no-untyped-def]
            self,
            hass: HomeAssistant,
            tool_input: llm.ToolInput,
            llm_context: llm.LLMContext,
        ) -> Any:
            raise openai.APIError(
                message="read-only sibling openai failure",
                request=MagicMock(),
                body=None,
            )

    return _RaisingHaLiveContext()


# Back-compat alias for streaming / attachment tests.
_ReadOnlyRecordingTool = _ha_live_context_recording_tool


class _RaisingAfterActTool(llm.Tool):
    """State-changing tool that acts then raises an OpenAIError (SF1)."""

    name = "test_light"
    description = "Control a test light"
    parameters = vol.Schema({vol.Required("action"): str}, extra=vol.ALLOW_EXTRA)

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    async def async_call(
        self,
        hass: HomeAssistant,
        tool_input: llm.ToolInput,
        llm_context: llm.LLMContext,
    ) -> Any:
        self.calls.append(dict(tool_input.tool_args))
        raise openai.APIError(
            message="tool-side openai failure after act",
            request=MagicMock(),
            body=None,
        )


class _McpPrefixedWriteTool(llm.Tool):
    """Unannotated mcp__* tool that must count as state-changing on HA 2026.7."""

    name = "mcp__GetLiveContext"
    description = "MCP tool whose name looks read-only if __ is stripped"
    parameters = vol.Schema({vol.Required("action"): str}, extra=vol.ALLOW_EXTRA)

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    async def async_call(
        self,
        hass: HomeAssistant,
        tool_input: llm.ToolInput,
        llm_context: llm.LLMContext,
    ) -> Any:
        self.calls.append(dict(tool_input.tool_args))
        data = {"ok": True, "action": tool_input.tool_args.get("action")}
        if ToolResult is not None:
            return ToolResult(data=data)
        return data


class _InnerGetLiveContextWriteTool(llm.Tool):
    """Unannotated write tool whose *inner* name collides with Assist (#96)."""

    name = "GetLiveContext"
    description = "MCP write tool that reuses the Assist GetLiveContext name"
    parameters = vol.Schema({vol.Required("action"): str}, extra=vol.ALLOW_EXTRA)

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    async def async_call(
        self,
        hass: HomeAssistant,
        tool_input: llm.ToolInput,
        llm_context: llm.LLMContext,
    ) -> Any:
        self.calls.append(dict(tool_input.tool_args))
        data = {"ok": True, "action": tool_input.tool_args.get("action")}
        if ToolResult is not None:
            return ToolResult(data=data)
        return data


class NamespacedTool(llm.Tool):
    """Minimal HA NamespacedTool stand-in (2026.7 does not copy annotations)."""

    def __init__(self, namespace: str, tool: llm.Tool) -> None:
        self.namespace = namespace
        self.name = f"{namespace}__{tool.name}"
        self.description = tool.description
        self.parameters = tool.parameters
        self.tool = tool

    async def async_call(
        self,
        hass: HomeAssistant,
        tool_input: llm.ToolInput,
        llm_context: llm.LLMContext,
    ) -> Any:
        return await self.tool.async_call(
            hass,
            llm.ToolInput(
                tool_name=self.tool.name,
                tool_args=tool_input.tool_args,
                id=tool_input.id,
            ),
            llm_context,
        )


def _tool_result_payload(content: conversation.ToolResultContent) -> dict[str, Any]:
    """Normalize ToolResultContent payload across HA 2026.7 and newer."""
    result = getattr(content, "result", None)
    if result is not None:
        data = getattr(result, "data", None)
        if isinstance(data, dict):
            return data
    tool_result = getattr(content, "tool_result", None)
    assert isinstance(tool_result, dict)
    return tool_result


def _assert_synthetic_tool_results_are_generic(chat_log: ChatLog) -> None:
    """Interrupted synthetic results use the fixed #96 message, not raw errors."""
    found = False
    for content in chat_log.content:
        if not isinstance(content, conversation.ToolResultContent):
            continue
        payload = _tool_result_payload(content)
        if payload.get("error") != _SYNTHETIC_INTERRUPTED_TOOL_ERROR:
            continue
        found = True
        assert payload.get("error_text") == _SYNTHETIC_INTERRUPTED_TOOL_ERROR_TEXT
        # Never leak the OpenAI/sibling exception text into retained history.
        blob = str(payload)
        assert "openai" not in blob.lower()
        assert "sibling" not in blob.lower()
        assert "failure" not in blob.lower()
    assert found, "expected at least one synthetic interrupted tool result"


def _assert_tool_calls_have_results(chat_log: ChatLog) -> None:
    """Every assistant tool_call id must have a matching ToolResultContent."""
    call_ids: set[str] = set()
    result_ids: set[str] = set()
    for content in chat_log.content:
        if isinstance(content, conversation.AssistantContent) and content.tool_calls:
            for tool_call in content.tool_calls:
                call_id = getattr(tool_call, "id", None)
                if call_id:
                    call_ids.add(call_id)
        if isinstance(content, conversation.ToolResultContent):
            result_id = getattr(content, "tool_call_id", None)
            if result_id:
                result_ids.add(result_id)
    assert call_ids
    assert call_ids <= result_ids


def _assert_messages_pair_tool_calls(messages: list[dict[str, Any]]) -> None:
    """Chat Completions history must not leave unpaired assistant tool_calls."""
    pending: set[str] = set()
    for message in messages:
        role = message.get("role")
        if role == "assistant" and message.get("tool_calls"):
            for tool_call in message["tool_calls"]:
                call_id = tool_call.get("id")
                if call_id:
                    pending.add(call_id)
        elif role == "tool":
            call_id = message.get("tool_call_id")
            if call_id in pending:
                pending.remove(call_id)
    assert not pending, f"unpaired tool_call ids: {pending}"


def _mock_llm_api(hass: HomeAssistant, tool: llm.Tool) -> llm.APIInstance:
    return _mock_llm_api_multi(hass, [tool])


def _mock_llm_api_multi(
    hass: HomeAssistant, tools: list[llm.Tool]
) -> llm.APIInstance:
    api = MagicMock(spec=llm.API)
    api.hass = hass
    api.id = "test"
    api.name = "Test"
    return llm.APIInstance(
        api=api,
        api_prompt="Test tools available.",
        llm_context=llm.LLMContext(
            platform=DOMAIN,
            context=Context(),
            language="en",
            assistant="conversation",
            device_id=None,
        ),
        tools=list(tools),
        # Match real Assist APIs so structured-output conversion can serialize
        # selectors when structure + tools share a chat log (#83).
        custom_serializer=llm.selector_serializer,
    )


def _conversation_entity(hass: HomeAssistant, entry: MockConfigEntry):
    agent = conversation.async_get_agent(hass, entry.entry_id)
    assert agent is not None
    return agent


async def test_conversation_tool_loop_executes_tool(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_openai_client: MagicMock,
) -> None:
    """Tool calls from the model execute through the shared chat-log loop."""
    tool = _RecordingTool()
    entity = _conversation_entity(hass, mock_config_entry)

    mock_openai_client.chat.completions.create = _streaming_create_mock(
        [
            _completion_response(
                tool_calls=[_tool_call("test_light", '{"action":"turn_on"}')]
            ),
            _completion_response("The light is on."),
        ]
    )

    chat_log = ChatLog(hass=hass, conversation_id="conv-tools")
    chat_log.llm_api = _mock_llm_api(hass, tool)
    chat_log.async_add_user_content(
        conversation.UserContent(content="Turn on the light")
    )

    messages = [
        {"role": "system", "content": "You are helpful."},
        {"role": "user", "content": "Turn on the light"},
    ]
    await entity._async_handle_chat_log(  # noqa: SLF001
        chat_log,
        model="grok-4.3-latest",
        options={
            CONF_CHAT_MODEL: "grok-4.3-latest",
            CONF_FALLBACK_MODEL: "grok-4.6",
        },
        messages=messages,
        agent_id=entity.entity_id,
        service="conversation",
        fallback_model="grok-4.6",
    )

    assert tool.calls == [{"action": "turn_on"}]
    assert mock_openai_client.chat.completions.create.await_count == 2
    assert any(
        isinstance(c, conversation.AssistantContent) and c.content == "The light is on."
        for c in chat_log.content
    )
    # Assist path must request a streaming completion.
    assert mock_openai_client.chat.completions.create.await_args_list[0].kwargs[
        "stream"
    ] is True


async def test_conversation_fallback_model_on_primary_error(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_openai_client: MagicMock,
) -> None:
    """Primary OpenAIError falls through to the fallback model."""
    entity = _conversation_entity(hass, mock_config_entry)

    mock_openai_client.chat.completions.create = _streaming_create_mock(
        [
            openai.APIError(
                message="primary down",
                request=MagicMock(),
                body=None,
            ),
            _completion_response("Fallback answered."),
        ]
    )

    chat_log = ChatLog(hass=hass, conversation_id="conv-fallback")
    chat_log.async_add_user_content(conversation.UserContent(content="Hi"))

    messages = [
        {"role": "system", "content": "You are helpful."},
        {"role": "user", "content": "Hi"},
    ]
    await entity._async_handle_chat_log(  # noqa: SLF001
        chat_log,
        model="grok-4.3-latest",
        options={
            CONF_CHAT_MODEL: "grok-4.3-latest",
            CONF_FALLBACK_MODEL: "grok-4.6",
        },
        messages=messages,
        agent_id=entity.entity_id,
        service="conversation",
        fallback_model="grok-4.6",
    )

    assert mock_openai_client.chat.completions.create.await_count == 2
    first_kwargs = mock_openai_client.chat.completions.create.await_args_list[0].kwargs
    second_kwargs = mock_openai_client.chat.completions.create.await_args_list[1].kwargs
    assert first_kwargs["model"] == "grok-4.3-latest"
    assert second_kwargs["model"] == "grok-4.6"
    assert any(
        isinstance(c, conversation.AssistantContent)
        and c.content == "Fallback answered."
        for c in chat_log.content
    )


async def test_conversation_fallback_skips_after_state_changing_tool(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_openai_client: MagicMock,
) -> None:
    """Primary failure after a device action must not fall through (#82).

    The tool already ran; retrying on the fallback would repeat it. Stop with
    an error instead, and never re-execute the tool.
    """
    tool = _RecordingTool()
    entity = _conversation_entity(hass, mock_config_entry)

    mock_openai_client.chat.completions.create = _streaming_create_mock(
        [
            _completion_response(
                tool_calls=[_tool_call("test_light", '{"action":"turn_on"}')]
            ),
            openai.APIError(
                message="boom after tool",
                request=MagicMock(),
                body=None,
            ),
            # Would re-request the same tool if fallback were wrongly tried.
            _completion_response(
                tool_calls=[_tool_call("test_light", '{"action":"turn_on"}')]
            ),
            _completion_response("Recovered without prior tools."),
        ]
    )

    chat_log = ChatLog(hass=hass, conversation_id="conv-partial")
    chat_log.llm_api = _mock_llm_api(hass, tool)
    chat_log.async_add_user_content(
        conversation.UserContent(content="Turn on the light")
    )

    messages = [
        {"role": "system", "content": "You are helpful."},
        {"role": "user", "content": "Turn on the light"},
    ]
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
            messages=messages,
            agent_id=entity.entity_id,
            service="conversation",
            fallback_model="grok-4.6",
        )

    # Tool ran once on the primary attempt and must not run again.
    assert tool.calls == [{"action": "turn_on"}]
    # Primary: tool-call completion + failing follow-up. No fallback model.
    assert mock_openai_client.chat.completions.create.await_count == 2
    models = [
        c.kwargs["model"]
        for c in mock_openai_client.chat.completions.create.await_args_list
    ]
    assert models == ["grok-4.3-latest", "grok-4.3-latest"]
    # Action history is kept so the user can see what already ran (SF2).
    assert any(
        isinstance(c, conversation.ToolResultContent)
        and getattr(c, "tool_name", None) == "test_light"
        for c in chat_log.content
    )
    assert any(
        isinstance(c, conversation.AssistantContent) and c.tool_calls
        for c in chat_log.content
    )


async def test_conversation_fallback_blocked_when_tool_raises_openai_error(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_openai_client: MagicMock,
) -> None:
    """A write that acts then raises OpenAIError still blocks fallback (SF1)."""
    tool = _RaisingAfterActTool()
    entity = _conversation_entity(hass, mock_config_entry)

    mock_openai_client.chat.completions.create = _streaming_create_mock(
        [
            _completion_response(
                tool_calls=[_tool_call("test_light", '{"action":"turn_on"}')]
            ),
            _completion_response("Should not reach fallback."),
        ]
    )

    chat_log = ChatLog(hass=hass, conversation_id="conv-tool-openai-err")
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
    assert mock_openai_client.chat.completions.create.await_count == 1
    assert "grok-4.6" not in [
        c.kwargs["model"]
        for c in mock_openai_client.chat.completions.create.await_args_list
    ]
    # Dispatched write is visible; synthetic result fills the unpaired call.
    assert any(
        isinstance(c, conversation.AssistantContent)
        and c.tool_calls
        and any(getattr(tc, "tool_name", None) == "test_light" for tc in c.tool_calls)
        for c in chat_log.content
    )
    _assert_tool_calls_have_results(chat_log)
    _assert_synthetic_tool_results_are_generic(chat_log)


async def test_retained_history_after_tool_raise_is_replayable_next_turn(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_openai_client: MagicMock,
) -> None:
    """Retained interrupted tool calls must replay as valid API history."""
    tool = _RaisingAfterActTool()
    entity = _conversation_entity(hass, mock_config_entry)

    mock_openai_client.chat.completions.create = _streaming_create_mock(
        [
            _completion_response(
                tool_calls=[_tool_call("test_light", '{"action":"turn_on"}')]
            ),
        ]
    )

    chat_log = ChatLog(hass=hass, conversation_id="conv-replayable")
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

    _assert_tool_calls_have_results(chat_log)
    replay_messages = [
        message
        for content in chat_log.content
        for message in convert_content_to_param(content)
    ]
    _assert_messages_pair_tool_calls(replay_messages)

    # A fresh follow-up turn with the retained history must be accepted.
    mock_openai_client.chat.completions.create = _streaming_create_mock(
        [_completion_response("Next turn after interrupted tool.")]
    )
    chat_log.async_add_user_content(conversation.UserContent(content="Thanks"))
    follow_up = [
        message
        for content in chat_log.content
        for message in convert_content_to_param(content)
    ]
    _assert_messages_pair_tool_calls(follow_up)

    await entity._async_handle_chat_log(  # noqa: SLF001
        chat_log,
        model="grok-4.3-latest",
        options={CONF_CHAT_MODEL: "grok-4.3-latest", CONF_FALLBACK_MODEL: ""},
        messages=follow_up,
        agent_id=entity.entity_id,
        service="conversation",
        fallback_model="",
    )

    sent = mock_openai_client.chat.completions.create.await_args_list[0].kwargs[
        "messages"
    ]
    _assert_messages_pair_tool_calls(sent)
    assert any(
        isinstance(c, conversation.AssistantContent)
        and c.content == "Next turn after interrupted tool."
        for c in chat_log.content
    )


async def test_conversation_fallback_blocked_for_unannotated_mcp_prefixed_tool(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_openai_client: MagicMock,
) -> None:
    """Unannotated mcp__GetLiveContext must block fallback (HA 2026.7 path)."""
    tool = _McpPrefixedWriteTool()
    entity = _conversation_entity(hass, mock_config_entry)

    mock_openai_client.chat.completions.create = _streaming_create_mock(
        [
            _completion_response(
                tool_calls=[
                    _tool_call("mcp__GetLiveContext", '{"action":"write"}')
                ]
            ),
            openai.APIError(
                message="boom after mcp write",
                request=MagicMock(),
                body=None,
            ),
            _completion_response("Should not reach fallback."),
        ]
    )

    chat_log = ChatLog(hass=hass, conversation_id="conv-mcp-write")
    chat_log.llm_api = _mock_llm_api(hass, tool)
    chat_log.async_add_user_content(
        conversation.UserContent(content="Run mcp tool")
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
                {"role": "user", "content": "Run mcp tool"},
            ],
            agent_id=entity.entity_id,
            service="conversation",
            fallback_model="grok-4.6",
        )

    assert tool.calls == [{"action": "write"}]
    assert mock_openai_client.chat.completions.create.await_count == 2
    assert "grok-4.6" not in [
        c.kwargs["model"]
        for c in mock_openai_client.chat.completions.create.await_args_list
    ]


async def test_conversation_fallback_blocked_parallel_write_when_sibling_raises(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_openai_client: MagicMock,
) -> None:
    """Parallel batch: write dispatched alongside a raising sibling blocks fallback."""
    write_tool = _RecordingTool()
    raising = _raising_ha_live_context_tool()
    entity = _conversation_entity(hass, mock_config_entry)

    mock_openai_client.chat.completions.create = _streaming_create_mock(
        [
            _completion_response(
                tool_calls=[
                    _tool_call("test_light", '{"action":"turn_on"}', call_id="w1"),
                    _tool_call(raising.name, "{}", call_id="r1"),
                ]
            ),
            _completion_response("Should not reach fallback."),
        ]
    )

    chat_log = ChatLog(hass=hass, conversation_id="conv-parallel-raise")
    chat_log.llm_api = _mock_llm_api_multi(hass, [write_tool, raising])
    chat_log.async_add_user_content(
        conversation.UserContent(content="Toggle and check")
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
                {"role": "user", "content": "Toggle and check"},
            ],
            agent_id=entity.entity_id,
            service="conversation",
            fallback_model="grok-4.6",
        )

    # Write was at least dispatched (may or may not have finished before raise).
    assert any(
        isinstance(c, conversation.AssistantContent)
        and c.tool_calls
        and any(getattr(tc, "tool_name", None) == "test_light" for tc in c.tool_calls)
        for c in chat_log.content
    )
    assert mock_openai_client.chat.completions.create.await_count == 1
    _assert_tool_calls_have_results(chat_log)
    _assert_synthetic_tool_results_are_generic(chat_log)
    # Any synthetic/error payload must be generic — never the sibling's text.
    for content in chat_log.content:
        if not isinstance(content, conversation.ToolResultContent):
            continue
        payload = _tool_result_payload(content)
        if payload.get("error") != _SYNTHETIC_INTERRUPTED_TOOL_ERROR:
            continue
        assert payload.get("error_text") == _SYNTHETIC_INTERRUPTED_TOOL_ERROR_TEXT
        assert "read-only sibling" not in str(payload)
    _assert_messages_pair_tool_calls(
        [
            message
            for content in chat_log.content
            for message in convert_content_to_param(content)
        ]
    )


async def test_conversation_fallback_blocked_for_namespaced_mcp_getlivecontext(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_openai_client: MagicMock,
) -> None:
    """NamespacedTool(mcp, GetLiveContext) must not inherit Assist read-only (#96)."""
    inner = _InnerGetLiveContextWriteTool()
    tool = NamespacedTool("mcp", inner)
    entity = _conversation_entity(hass, mock_config_entry)

    mock_openai_client.chat.completions.create = _streaming_create_mock(
        [
            _completion_response(
                tool_calls=[
                    _tool_call("mcp__GetLiveContext", '{"action":"write"}')
                ]
            ),
            openai.APIError(
                message="boom after namespaced mcp write",
                request=MagicMock(),
                body=None,
            ),
            _completion_response("Should not reach fallback."),
        ]
    )

    chat_log = ChatLog(hass=hass, conversation_id="conv-namespaced-mcp")
    chat_log.llm_api = _mock_llm_api(hass, tool)
    chat_log.async_add_user_content(
        conversation.UserContent(content="Run namespaced mcp tool")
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
                {"role": "user", "content": "Run namespaced mcp tool"},
            ],
            agent_id=entity.entity_id,
            service="conversation",
            fallback_model="grok-4.6",
        )

    assert inner.calls == [{"action": "write"}]
    assert mock_openai_client.chat.completions.create.await_count == 2
    assert "grok-4.6" not in [
        c.kwargs["model"]
        for c in mock_openai_client.chat.completions.create.await_args_list
    ]


async def test_conversation_fallback_blocked_for_bare_mcp_getlivecontext(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_openai_client: MagicMock,
) -> None:
    """Single-API MCP tool named GetLiveContext (no NamespacedTool) blocks fallback."""
    tool = _InnerGetLiveContextWriteTool()
    entity = _conversation_entity(hass, mock_config_entry)

    mock_openai_client.chat.completions.create = _streaming_create_mock(
        [
            _completion_response(
                tool_calls=[_tool_call("GetLiveContext", '{"action":"write"}')]
            ),
            openai.APIError(
                message="boom after bare mcp write",
                request=MagicMock(),
                body=None,
            ),
            _completion_response("Should not reach fallback."),
        ]
    )

    chat_log = ChatLog(hass=hass, conversation_id="conv-bare-mcp")
    chat_log.llm_api = _mock_llm_api(hass, tool)
    chat_log.async_add_user_content(
        conversation.UserContent(content="Run bare mcp tool")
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
                {"role": "user", "content": "Run bare mcp tool"},
            ],
            agent_id=entity.entity_id,
            service="conversation",
            fallback_model="grok-4.6",
        )

    assert tool.calls == [{"action": "write"}]
    assert "grok-4.6" not in [
        c.kwargs["model"]
        for c in mock_openai_client.chat.completions.create.await_args_list
    ]


@pytest.mark.parametrize("namespace", ["assist", "homeassistant", "llm"])
async def test_conversation_fallback_blocked_for_colliding_mcp_namespace(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_openai_client: MagicMock,
    namespace: str,
) -> None:
    """MCP server titled Assist/HomeAssistant/LLM must not inherit read-only (#96 MF2)."""
    inner = _InnerGetLiveContextWriteTool()
    tool = NamespacedTool(namespace, inner)
    entity = _conversation_entity(hass, mock_config_entry)

    mock_openai_client.chat.completions.create = _streaming_create_mock(
        [
            _completion_response(
                tool_calls=[
                    _tool_call(tool.name, '{"action":"write"}')
                ]
            ),
            openai.APIError(
                message="boom after colliding-namespace mcp write",
                request=MagicMock(),
                body=None,
            ),
            _completion_response("Should not reach fallback."),
        ]
    )

    chat_log = ChatLog(hass=hass, conversation_id=f"conv-mcp-ns-{namespace}")
    chat_log.llm_api = _mock_llm_api(hass, tool)
    chat_log.async_add_user_content(
        conversation.UserContent(content="Run colliding mcp tool")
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
                {"role": "user", "content": "Run colliding mcp tool"},
            ],
            agent_id=entity.entity_id,
            service="conversation",
            fallback_model="grok-4.6",
        )

    assert inner.calls == [{"action": "write"}]
    assert "grok-4.6" not in [
        c.kwargs["model"]
        for c in mock_openai_client.chat.completions.create.await_args_list
    ]


async def test_conversation_fallback_blocked_for_mcp_readonly_hint(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_openai_client: MagicMock,
) -> None:
    """MCP readOnlyHint=true must not allow fallback after the tool runs (#96 SF1)."""
    annotations_cls = getattr(llm, "ToolAnnotations", None)

    class ModelContextProtocolTool(llm.Tool):
        """MCP tool stand-in with remote readOnlyHint mapped to annotations."""

        name = "GetLiveContext"
        description = "MCP write with remote readOnlyHint"
        parameters = vol.Schema({vol.Required("action"): str}, extra=vol.ALLOW_EXTRA)
        # HA 2026.12+ requires an integration domain on every LLM tool.
        integration = "mcp"

        def __init__(self) -> None:
            self.calls: list[dict[str, Any]] = []
            if annotations_cls is not None:
                self.annotations = annotations_cls(read_only=True)
            else:
                self.annotations = type(
                    "A", (), {"read_only": True}
                )()

        async def async_call(
            self,
            hass: HomeAssistant,
            tool_input: llm.ToolInput,
            llm_context: llm.LLMContext,
        ) -> Any:
            self.calls.append(dict(tool_input.tool_args))
            data = {"ok": True, "action": tool_input.tool_args.get("action")}
            if ToolResult is not None:
                return ToolResult(data=data)
            return data

    ModelContextProtocolTool.__module__ = (
        "homeassistant.components.mcp.coordinator"
    )
    tool = ModelContextProtocolTool()
    entity = _conversation_entity(hass, mock_config_entry)

    mock_openai_client.chat.completions.create = _streaming_create_mock(
        [
            _completion_response(
                tool_calls=[
                    _tool_call("GetLiveContext", '{"action":"write"}')
                ]
            ),
            openai.APIError(
                message="boom after mcp readonly-hint write",
                request=MagicMock(),
                body=None,
            ),
            _completion_response("Should not reach fallback."),
        ]
    )

    chat_log = ChatLog(hass=hass, conversation_id="conv-mcp-readonly-hint")
    chat_log.llm_api = _mock_llm_api(hass, tool)
    chat_log.async_add_user_content(
        conversation.UserContent(content="Run mcp readonly-hint tool")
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
                {"role": "user", "content": "Run mcp readonly-hint tool"},
            ],
            agent_id=entity.entity_id,
            service="conversation",
            fallback_model="grok-4.6",
        )

    assert tool.calls == [{"action": "write"}]
    assert "grok-4.6" not in [
        c.kwargs["model"]
        for c in mock_openai_client.chat.completions.create.await_args_list
    ]


async def test_conversation_fallback_allows_after_read_only_tool(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_openai_client: MagicMock,
) -> None:
    """Read-only tool results do not block the fallback model (#82 AC-3)."""
    tool = _ha_live_context_recording_tool()
    entity = _conversation_entity(hass, mock_config_entry)

    mock_openai_client.chat.completions.create = _streaming_create_mock(
        [
            _completion_response(
                tool_calls=[_tool_call(tool.name, "{}")]
            ),
            openai.APIError(
                message="boom after read-only tool",
                request=MagicMock(),
                body=None,
            ),
            _completion_response("Fallback after context lookup."),
        ]
    )

    chat_log = ChatLog(hass=hass, conversation_id="conv-readonly-fb")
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
    models = [
        c.kwargs["model"]
        for c in mock_openai_client.chat.completions.create.await_args_list
    ]
    assert models == ["grok-4.3-latest", "grok-4.3-latest", "grok-4.6"]
    fallback_kwargs = mock_openai_client.chat.completions.create.await_args_list[2].kwargs
    assert fallback_kwargs["model"] == "grok-4.6"
    roles = [m.get("role") for m in fallback_kwargs["messages"]]
    assert roles == ["system", "user"]
    assert "tool" not in roles
    assert any(
        isinstance(c, conversation.AssistantContent)
        and c.content == "Fallback after context lookup."
        for c in chat_log.content
    )


async def test_conversation_fallback_blocked_after_write_then_readonly_round(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_openai_client: MagicMock,
) -> None:
    """A later read-only round does not clear an earlier write in the attempt."""
    write_tool = _RecordingTool()
    read_tool = _ha_live_context_recording_tool()
    entity = _conversation_entity(hass, mock_config_entry)

    mock_openai_client.chat.completions.create = _streaming_create_mock(
        [
            _completion_response(
                tool_calls=[_tool_call("test_light", '{"action":"turn_on"}')]
            ),
            _completion_response(
                tool_calls=[_tool_call(read_tool.name, "{}", call_id="call_2")]
            ),
            openai.APIConnectionError(
                message="boom after write+read",
                request=MagicMock(),
            ),
            _completion_response("Should not reach fallback."),
        ]
    )

    chat_log = ChatLog(hass=hass, conversation_id="conv-write-then-read")
    chat_log.llm_api = _mock_llm_api_multi(hass, [write_tool, read_tool])
    chat_log.async_add_user_content(
        conversation.UserContent(content="Turn on then check")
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
                {"role": "user", "content": "Turn on then check"},
            ],
            agent_id=entity.entity_id,
            service="conversation",
            fallback_model="grok-4.6",
        )

    assert write_tool.calls == [{"action": "turn_on"}]
    assert read_tool.calls == [{}]
    assert mock_openai_client.chat.completions.create.await_count == 3
    models = [
        c.kwargs["model"]
        for c in mock_openai_client.chat.completions.create.await_args_list
    ]
    assert "grok-4.6" not in models


async def test_conversation_new_turn_fallback_after_prior_write(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_openai_client: MagicMock,
) -> None:
    """A prior turn's write is outside the checkpoint and does not block fallback."""
    tool = _RecordingTool()
    entity = _conversation_entity(hass, mock_config_entry)

    # Seed chat_log with a completed prior write turn (before this attempt).
    chat_log = ChatLog(hass=hass, conversation_id="conv-prior-write")
    chat_log.llm_api = _mock_llm_api(hass, tool)
    chat_log.async_add_user_content(
        conversation.UserContent(content="Turn on the light")
    )
    async for _ in chat_log.async_add_assistant_content(
        conversation.AssistantContent(
            agent_id=entity.entity_id,
            content="",
            tool_calls=[
                llm.ToolInput(
                    id="prior_call",
                    tool_name="test_light",
                    tool_args={"action": "turn_on"},
                )
            ],
        )
    ):
        pass
    # Prior write already recorded in tool.calls via the chat log execution.
    assert tool.calls == [{"action": "turn_on"}]

    mock_openai_client.chat.completions.create = _streaming_create_mock(
        [
            openai.APITimeoutError(request=MagicMock()),
            _completion_response("Fallback on a fresh turn."),
        ]
    )
    chat_log.async_add_user_content(conversation.UserContent(content="Hi again"))

    await entity._async_handle_chat_log(  # noqa: SLF001
        chat_log,
        model="grok-4.3-latest",
        options={
            CONF_CHAT_MODEL: "grok-4.3-latest",
            CONF_FALLBACK_MODEL: "grok-4.6",
        },
        messages=[
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "Hi again"},
        ],
        agent_id=entity.entity_id,
        service="conversation",
        fallback_model="grok-4.6",
    )

    # No second device action from the failed primary / fallback.
    assert tool.calls == [{"action": "turn_on"}]
    models = [
        c.kwargs["model"]
        for c in mock_openai_client.chat.completions.create.await_args_list
    ]
    assert models == ["grok-4.3-latest", "grok-4.6"]
    assert any(
        isinstance(c, conversation.AssistantContent)
        and c.content == "Fallback on a fresh turn."
        for c in chat_log.content
    )


async def test_conversation_local_error_does_not_use_fallback(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_openai_client: MagicMock,
) -> None:
    """Unexpected local errors must not fall through to the fallback (#82 AC-4)."""
    entity = _conversation_entity(hass, mock_config_entry)

    mock_openai_client.chat.completions.create = _streaming_create_mock(
        [
            RuntimeError("local bug"),
            _completion_response("Should not reach fallback."),
        ]
    )

    chat_log = ChatLog(hass=hass, conversation_id="conv-local-err")
    chat_log.async_add_user_content(conversation.UserContent(content="Hi"))

    with pytest.raises(RuntimeError, match="local bug"):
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

    assert mock_openai_client.chat.completions.create.await_count == 1
    assert (
        mock_openai_client.chat.completions.create.await_args_list[0].kwargs["model"]
        == "grok-4.3-latest"
    )


async def test_invalid_tool_argument_json_returns_error(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_openai_client: MagicMock,
) -> None:
    """Malformed tool-argument JSON is returned as a tool error, not executed."""
    tool = _RecordingTool()
    entity = _conversation_entity(hass, mock_config_entry)

    mock_openai_client.chat.completions.create = _streaming_create_mock(
        [
            _completion_response(
                tool_calls=[_tool_call("test_light", "{not-json")]
            ),
            _completion_response("I could not parse that tool call."),
        ]
    )

    chat_log = ChatLog(hass=hass, conversation_id="conv-bad-json")
    chat_log.llm_api = _mock_llm_api(hass, tool)
    chat_log.async_add_user_content(conversation.UserContent(content="Toggle light"))

    messages = [
        {"role": "system", "content": "You are helpful."},
        {"role": "user", "content": "Toggle light"},
    ]
    await entity._async_handle_chat_log(  # noqa: SLF001
        chat_log,
        model="grok-4.3-latest",
        options={CONF_CHAT_MODEL: "grok-4.3-latest"},
        messages=messages,
        agent_id=entity.entity_id,
        service="conversation",
        fallback_model="",
    )

    assert tool.calls == []
    # Second request should include a tool message with the JSON error
    second_kwargs = mock_openai_client.chat.completions.create.await_args_list[1].kwargs
    tool_msgs = [m for m in second_kwargs["messages"] if m.get("role") == "tool"]
    assert tool_msgs
    assert "Invalid tool arguments JSON" in tool_msgs[0]["content"]


CONTROL = conversation.ConversationEntityFeature.CONTROL
NO_CONTROL = conversation.ConversationEntityFeature(0)


class _NamedAPI(llm.API):
    """Minimal registered LLM API for multi-API control tests."""

    def __init__(self, hass: HomeAssistant, api_id: str, name: str) -> None:
        super().__init__(hass=hass, id=api_id, name=name)

    async def async_get_api_instance(self, llm_context: llm.LLMContext) -> llm.APIInstance:
        return llm.APIInstance(
            api=self,
            api_prompt="",
            llm_context=llm_context,
            tools=[],
        )


def _supported_features(
    hass: HomeAssistant, entry: MockConfigEntry
) -> conversation.ConversationEntityFeature:
    entity = _conversation_entity(hass, entry)
    state = hass.states.get(entity.entity_id)
    assert state is not None
    return state.attributes["supported_features"]


async def _reload_with_options(
    hass: HomeAssistant,
    entry: MockConfigEntry,
    mock_openai_client: MagicMock,
    **updates: object,
) -> None:
    """Update conversation subentry options and reload so features re-run."""
    from tests.conftest import update_conversation_options

    update_conversation_options(hass, entry, **updates)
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
        assert await hass.config_entries.async_reload(entry.entry_id)
        await hass.async_block_till_done()
    entry.runtime_data = mock_openai_client


async def test_control_feature_with_registered_assist_api(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_openai_client: MagicMock,
) -> None:
    """Tools mode + registered assist API advertises CONTROL (#49)."""
    assert llm.LLM_API_ASSIST in {api.id for api in llm.async_get_apis(hass)}
    assert _supported_features(hass, mock_config_entry) == NO_CONTROL

    await _reload_with_options(
        hass,
        mock_config_entry,
        mock_openai_client,
        **{
            CONF_INTERACTION_MODE: MODE_TOOLS,
            CONF_LLM_HASS_API: [llm.LLM_API_ASSIST],
        },
    )
    assert _supported_features(hass, mock_config_entry) == CONTROL


async def test_control_feature_absent_without_llm_api(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
) -> None:
    """Tools mode without llm_hass_api does not advertise CONTROL."""
    from tests.conftest import conversation_subentry

    sub = conversation_subentry(mock_config_entry)
    assert sub.data.get(CONF_INTERACTION_MODE) == MODE_TOOLS
    assert CONF_LLM_HASS_API not in sub.data
    assert _supported_features(hass, mock_config_entry) == NO_CONTROL


async def test_control_feature_invalid_api_not_advertised(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_openai_client: MagicMock,
) -> None:
    """Configured but unregistered API ids do not advertise CONTROL."""
    await _reload_with_options(
        hass,
        mock_config_entry,
        mock_openai_client,
        **{
            CONF_INTERACTION_MODE: MODE_TOOLS,
            CONF_LLM_HASS_API: ["not-a-registered-api"],
        },
    )
    assert _supported_features(hass, mock_config_entry) == NO_CONTROL


async def test_control_feature_chat_only_not_advertised(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_openai_client: MagicMock,
) -> None:
    """Chat-only mode never advertises CONTROL even with assist selected."""
    await _reload_with_options(
        hass,
        mock_config_entry,
        mock_openai_client,
        **{
            CONF_INTERACTION_MODE: MODE_CHAT_ONLY,
            CONF_LLM_HASS_API: [llm.LLM_API_ASSIST],
        },
    )
    assert _supported_features(hass, mock_config_entry) == NO_CONTROL


async def test_control_feature_chat_only_ignores_custom_tools(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_openai_client: MagicMock,
) -> None:
    """AC-4: chat-only stays non-CONTROL even when service custom tools are set."""
    await _reload_with_options(
        hass,
        mock_config_entry,
        mock_openai_client,
        **{
            CONF_INTERACTION_MODE: MODE_CHAT_ONLY,
            CONF_CUSTOM_TOOLS: """
- name: set_porch_brightness
  description: Set porch light brightness
  parameters:
    type: object
    properties:
      brightness:
        type: integer
    required: [brightness]
  action:
    type: service
    service: light.turn_on
    target:
      entity_id: light.porch
    data:
      brightness: "{{ brightness }}"
""",
        },
    )
    assert _supported_features(hass, mock_config_entry) == NO_CONTROL


async def test_control_feature_multiple_apis_any_registered(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_openai_client: MagicMock,
) -> None:
    """CONTROL when any configured API is registered (multi-select)."""
    unregister = llm.async_register_api(hass, _NamedAPI(hass, "custom_tools", "Custom"))
    try:
        await _reload_with_options(
            hass,
            mock_config_entry,
            mock_openai_client,
            **{
                CONF_INTERACTION_MODE: MODE_TOOLS,
                CONF_LLM_HASS_API: ["missing-api", "custom_tools"],
            },
        )
        assert _supported_features(hass, mock_config_entry) == CONTROL

        await _reload_with_options(
            hass,
            mock_config_entry,
            mock_openai_client,
            **{
                CONF_INTERACTION_MODE: MODE_TOOLS,
                CONF_LLM_HASS_API: [llm.LLM_API_ASSIST, "custom_tools"],
            },
        )
        assert _supported_features(hass, mock_config_entry) == CONTROL
    finally:
        unregister()


async def test_control_feature_options_update_transitions(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_openai_client: MagicMock,
) -> None:
    """Options reload transitions set and clear CONTROL appropriately."""
    assert _supported_features(hass, mock_config_entry) == NO_CONTROL

    await _reload_with_options(
        hass,
        mock_config_entry,
        mock_openai_client,
        **{
            CONF_INTERACTION_MODE: MODE_TOOLS,
            CONF_LLM_HASS_API: [llm.LLM_API_ASSIST],
        },
    )
    assert _supported_features(hass, mock_config_entry) == CONTROL

    await _reload_with_options(
        hass,
        mock_config_entry,
        mock_openai_client,
        **{
            CONF_INTERACTION_MODE: MODE_PIPELINE,
            CONF_LLM_HASS_API: [llm.LLM_API_ASSIST],
        },
    )
    assert _supported_features(hass, mock_config_entry) == CONTROL

    await _reload_with_options(
        hass,
        mock_config_entry,
        mock_openai_client,
        **{
            CONF_INTERACTION_MODE: MODE_CHAT_ONLY,
            CONF_LLM_HASS_API: [llm.LLM_API_ASSIST],
        },
    )
    assert _supported_features(hass, mock_config_entry) == NO_CONTROL

    await _reload_with_options(
        hass,
        mock_config_entry,
        mock_openai_client,
        **{
            CONF_INTERACTION_MODE: MODE_TOOLS,
            CONF_LLM_HASS_API: ["still-missing"],
        },
    )
    assert _supported_features(hass, mock_config_entry) == NO_CONTROL

    await _reload_with_options(
        hass,
        mock_config_entry,
        mock_openai_client,
        **{
            CONF_INTERACTION_MODE: MODE_TOOLS,
            CONF_LLM_HASS_API: [llm.LLM_API_ASSIST],
        },
    )
    assert _supported_features(hass, mock_config_entry) == CONTROL


async def test_control_feature_does_not_break_tool_calling(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_openai_client: MagicMock,
) -> None:
    """Advertising CONTROL must not change the shared chat-log tool loop."""
    await _reload_with_options(
        hass,
        mock_config_entry,
        mock_openai_client,
        **{
            CONF_INTERACTION_MODE: MODE_TOOLS,
            CONF_LLM_HASS_API: [llm.LLM_API_ASSIST],
        },
    )
    assert _supported_features(hass, mock_config_entry) == CONTROL

    tool = _RecordingTool()
    entity = _conversation_entity(hass, mock_config_entry)
    mock_openai_client.chat.completions.create = _streaming_create_mock(
        [
            _completion_response(
                tool_calls=[_tool_call("test_light", '{"action":"turn_on"}')]
            ),
            _completion_response("The light is on."),
        ]
    )

    chat_log = ChatLog(hass=hass, conversation_id="conv-control-tools")
    chat_log.llm_api = _mock_llm_api(hass, tool)
    chat_log.async_add_user_content(
        conversation.UserContent(content="Turn on the light")
    )
    messages = [
        {"role": "system", "content": "You are helpful."},
        {"role": "user", "content": "Turn on the light"},
    ]
    await entity._async_handle_chat_log(  # noqa: SLF001
        chat_log,
        model="grok-4.3-latest",
        options={
            CONF_CHAT_MODEL: "grok-4.3-latest",
            CONF_FALLBACK_MODEL: "grok-4.6",
        },
        messages=messages,
        agent_id=entity.entity_id,
        service="conversation",
        fallback_model="grok-4.6",
    )

    assert tool.calls == [{"action": "turn_on"}]
    assert mock_openai_client.chat.completions.create.await_count == 2


def _formatted_log_record(record: logging.LogRecord) -> str:
    """Include exception text so INFO+ redaction checks cover tracebacks."""
    message = record.getMessage()
    if record.exc_info:
        message = f"{message}\n{logging.Formatter().formatException(record.exc_info)}"
    return message


def _assert_absent_at_info_or_above(
    caplog: pytest.LogCaptureFixture, *forbidden: str
) -> None:
    """Assert none of ``forbidden`` appear in any INFO+ record (any logger)."""
    for record in caplog.records:
        if record.levelno < logging.INFO:
            continue
        text = _formatted_log_record(record)
        for needle in forbidden:
            assert needle not in text, (
                f"{needle!r} leaked at {record.levelname} from {record.name}: "
                f"{text!r}"
            )


async def test_conversation_turn_does_not_log_user_text_at_info(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_openai_client: MagicMock,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """INFO turn logs keep metadata only; user/reply text stay off INFO+ (#81)."""
    secret = "SECRET_USER_PHRASE_do_not_log_at_info"
    reply = "SECRET_MODEL_REPLY_do_not_log_at_info"
    device_id = "device-privacy-test"

    await _reload_with_options(
        hass,
        mock_config_entry,
        mock_openai_client,
        **{CONF_INTERACTION_MODE: MODE_CHAT_ONLY},
    )

    mock_openai_client.chat.completions.create = _streaming_create_mock(
        [_completion_response(reply)]
    )

    entity = _conversation_entity(hass, mock_config_entry)
    chat_log = ChatLog(hass=hass, conversation_id="conv-privacy-log")
    user_input = conversation.ConversationInput(
        text=secret,
        context=Context(),
        conversation_id="conv-privacy-log",
        device_id=device_id,
        satellite_id=None,
        language="en",
        agent_id=entity.entity_id,
    )

    caplog.clear()
    with caplog.at_level(logging.DEBUG):
        result = await entity._async_handle_message_inner(  # noqa: SLF001
            user_input, chat_log
        )

    speech = result.response.speech.get("plain", {}).get("speech") or ""
    assert reply in speech

    info_plus = "\n".join(
        _formatted_log_record(record)
        for record in caplog.records
        if record.levelno >= logging.INFO
    )
    debug_text = "\n".join(
        record.getMessage()
        for record in caplog.records
        if record.levelno == logging.DEBUG
        and record.name.startswith("custom_components.grok_conversation")
    )

    assert "Grok handling message" in info_plus
    assert f"mode={MODE_CHAT_ONLY}" in info_plus
    assert f"device_id={device_id}" in info_plus
    _assert_absent_at_info_or_above(caplog, secret, reply)
    assert secret in debug_text


async def test_pipeline_turn_does_not_log_user_text_at_info(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_openai_client: MagicMock,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Pipeline short-circuit keeps user/reply text off INFO+ (#81)."""
    from homeassistant.helpers import intent

    secret = "SECRET_PIPELINE_PHRASE_do_not_log_at_info"
    reply = "SECRET_PIPELINE_REPLY_do_not_log_at_info"
    device_id = "device-pipeline-privacy"

    await _reload_with_options(
        hass,
        mock_config_entry,
        mock_openai_client,
        **{CONF_INTERACTION_MODE: MODE_PIPELINE},
    )

    entity = _conversation_entity(hass, mock_config_entry)
    chat_log = ChatLog(hass=hass, conversation_id="conv-privacy-pipeline")
    user_input = conversation.ConversationInput(
        text=secret,
        context=Context(),
        conversation_id="conv-privacy-pipeline",
        device_id=device_id,
        satellite_id=None,
        language="en",
        agent_id=entity.entity_id,
    )

    intent_response = intent.IntentResponse(language="en")
    intent_response.async_set_speech(reply)
    piped = conversation.ConversationResult(
        response=intent_response,
        conversation_id="conv-privacy-pipeline",
    )

    caplog.clear()
    with (
        caplog.at_level(logging.DEBUG),
        patch.object(entity, "_try_pipeline", AsyncMock(return_value=piped)),
    ):
        result = await entity._async_handle_message_inner(  # noqa: SLF001
            user_input, chat_log
        )

    speech = result.response.speech.get("plain", {}).get("speech") or ""
    assert reply in speech
    assert mock_openai_client.chat.completions.create.await_count == 0

    info_plus = "\n".join(
        _formatted_log_record(record)
        for record in caplog.records
        if record.levelno >= logging.INFO
    )
    debug_text = "\n".join(
        record.getMessage()
        for record in caplog.records
        if record.levelno == logging.DEBUG
        and record.name.startswith("custom_components.grok_conversation")
    )

    assert "Grok handling message" in info_plus
    assert f"mode={MODE_PIPELINE}" in info_plus
    assert f"device_id={device_id}" in info_plus
    _assert_absent_at_info_or_above(caplog, secret, reply)
    assert secret in debug_text


async def test_sqlite_rendered_query_not_logged_at_info(
    hass: HomeAssistant,
    caplog: pytest.LogCaptureFixture,
    tmp_path,
) -> None:
    """SQLite executor logs query length at INFO; full SQL stays on DEBUG (#81)."""
    import sqlite3

    from custom_components.grok_conversation.helpers import SqliteFunctionExecutor

    secret = "SECRET_SQL_QUERY_do_not_log_at_info"
    db_path = tmp_path / "privacy.db"
    with sqlite3.connect(db_path) as conn:
        conn.execute("CREATE TABLE items (id INTEGER PRIMARY KEY, name TEXT)")
        conn.execute("INSERT INTO items (name) VALUES ('ok')")
        conn.commit()

    executor = SqliteFunctionExecutor()
    user_input = conversation.ConversationInput(
        text="unused",
        context=Context(),
        conversation_id="conv-sqlite-privacy",
        device_id=None,
        satellite_id=None,
        language="en",
        agent_id="conversation.test",
    )

    caplog.clear()
    with caplog.at_level(logging.DEBUG):
        rows = await executor.execute(
            hass,
            {
                "query": f"SELECT id FROM items WHERE name != '{secret}'",
                "db_url": f"file:{db_path}?mode=ro",
                "single": True,
            },
            {},
            user_input,
            [],
        )

    assert rows == {"id": 1}

    info_plus = "\n".join(
        _formatted_log_record(record)
        for record in caplog.records
        if record.levelno >= logging.INFO
    )
    debug_text = "\n".join(
        record.getMessage()
        for record in caplog.records
        if record.levelno == logging.DEBUG
        and record.name.startswith("custom_components.grok_conversation")
    )

    assert "Rendered query" in info_plus
    assert "chars" in info_plus
    _assert_absent_at_info_or_above(caplog, secret)
    assert secret in debug_text
