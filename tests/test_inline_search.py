"""Tests for Live Search in-loop tools (1.12.0 item 3)."""

from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock, MagicMock

import openai
import pytest
import voluptuous as vol
from homeassistant.components import conversation
from homeassistant.components.conversation.chat_log import ChatLog
from homeassistant.core import Context, HomeAssistant
from homeassistant.helpers import llm
from pytest_homeassistant_custom_component.common import MockConfigEntry

from custom_components.grok_conversation.api_helpers import (
    chat_messages_to_responses_input,
    chat_tool_to_responses_function,
    extract_responses_function_calls,
    normalize_live_search_strategy,
)
from custom_components.grok_conversation.const import (
    CONF_CHAT_MODEL,
    CONF_FALLBACK_MODEL,
    CONF_INTERACTION_MODE,
    CONF_LIVE_SEARCH,
    CONF_LIVE_SEARCH_STRATEGY,
    LIVE_SEARCH_STRATEGY_INLINE,
    LIVE_SEARCH_STRATEGY_PRESEARCH,
    MODE_CHAT_ONLY,
    RECOMMENDED_LIVE_SEARCH_STRATEGY,
)
from custom_components.grok_conversation.entity import format_tool

from test_conversation import (
    _RecordingTool,
    _completion_response,
    _conversation_entity,
    _mock_llm_api,
    _streaming_create_mock,
)

ToolResult = getattr(llm, "ToolResult", None)


def test_normalize_live_search_strategy_defaults_to_presearch() -> None:
    """Missing / unknown strategy must keep the legacy presearch path."""
    assert normalize_live_search_strategy(None) == RECOMMENDED_LIVE_SEARCH_STRATEGY
    assert normalize_live_search_strategy("") == LIVE_SEARCH_STRATEGY_PRESEARCH
    assert normalize_live_search_strategy("nope") == LIVE_SEARCH_STRATEGY_PRESEARCH
    assert (
        normalize_live_search_strategy("presearch") == LIVE_SEARCH_STRATEGY_PRESEARCH
    )
    assert normalize_live_search_strategy("inline") == LIVE_SEARCH_STRATEGY_INLINE
    assert normalize_live_search_strategy("two-pass") == LIVE_SEARCH_STRATEGY_PRESEARCH
    assert normalize_live_search_strategy("in_loop") == LIVE_SEARCH_STRATEGY_INLINE


def test_chat_tool_to_responses_function_flattens() -> None:
    """Chat Completions nested function tools become Responses flat tools."""

    class _T(llm.Tool):
        name = "HassTurnOn"
        description = "Turn something on"
        parameters = vol.Schema({vol.Required("name"): str})

        async def async_call(self, *args: Any, **kwargs: Any) -> Any:
            return {}

    nested = format_tool(_T(), llm.selector_serializer)
    flat = chat_tool_to_responses_function(nested)
    assert flat["type"] == "function"
    assert flat["name"] == "HassTurnOn"
    assert "function" not in flat
    assert flat["parameters"]["type"] == "object"


def test_extract_responses_function_calls_ignores_server_tools() -> None:
    """Only client function_call items are returned."""
    from types import SimpleNamespace

    response = MagicMock()
    response.output = [
        SimpleNamespace(type="web_search_call"),
        SimpleNamespace(
            type="function_call",
            call_id="call_1",
            name="test_light",
            arguments='{"action":"on"}',
        ),
        {"type": "x_search_call"},
        {
            "type": "function_call",
            "call_id": "call_2",
            "name": "test_light",
            "arguments": '{"action":"off"}',
        },
    ]
    assert extract_responses_function_calls(response) == [
        {"call_id": "call_1", "name": "test_light", "arguments": '{"action":"on"}'},
        {"call_id": "call_2", "name": "test_light", "arguments": '{"action":"off"}'},
    ]


def test_chat_messages_to_responses_input_handles_tools() -> None:
    """Tool history maps to function_call / function_call_output items."""
    items, instructions = chat_messages_to_responses_input(
        [
            {"role": "system", "content": "Be helpful."},
            {"role": "user", "content": "Hi"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "c1",
                        "type": "function",
                        "function": {
                            "name": "test_light",
                            "arguments": '{"action":"on"}',
                        },
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "c1", "content": '{"ok":true}'},
        ],
        system_prompt="Extra",
    )
    assert instructions == "Extra\n\nBe helpful."
    assert items[0] == {"role": "user", "content": "Hi"}
    assert items[1]["type"] == "function_call"
    assert items[1]["call_id"] == "c1"
    assert items[2] == {
        "type": "function_call_output",
        "call_id": "c1",
        "output": '{"ok":true}',
    }


def _responses_payload(
    *,
    text: str = "",
    function_calls: list[dict[str, str]] | None = None,
    response_id: str = "resp_1",
    prompt_tokens: int = 10,
    completion_tokens: int = 5,
    cached_tokens: int = 0,
):
    """Minimal Responses API-like object."""
    output: list[Any] = []
    if text:
        part = MagicMock()
        part.type = "output_text"
        part.text = text
        msg = MagicMock()
        msg.type = "message"
        msg.content = [part]
        output.append(msg)
    for fc in function_calls or []:
        item = MagicMock()
        item.type = "function_call"
        item.call_id = fc["call_id"]
        item.name = fc["name"]
        item.arguments = fc["arguments"]
        output.append(item)

    usage = MagicMock()
    usage.input_tokens = prompt_tokens
    usage.output_tokens = completion_tokens
    usage.prompt_tokens = None
    usage.completion_tokens = None
    usage.input_tokens_details = MagicMock(cached_tokens=cached_tokens)
    usage.prompt_tokens_details = None

    response = MagicMock()
    response.id = response_id
    response.output = output
    response.output_text = text
    response.citations = None
    response.usage = usage
    return response


async def test_inline_search_mixed_tools_one_loop(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_openai_client: MagicMock,
) -> None:
    """Inline strategy: one Responses call carries web_search + HA function."""
    tool = _RecordingTool()
    entity = _conversation_entity(hass, mock_config_entry)

    mock_openai_client.responses.create = AsyncMock(
        side_effect=[
            _responses_payload(
                function_calls=[
                    {
                        "call_id": "call_1",
                        "name": "test_light",
                        "arguments": '{"action":"turn_on"}',
                    }
                ],
                response_id="resp_a",
            ),
            _responses_payload(text="Light is on.", response_id="resp_b"),
        ]
    )
    # Chat Completions must not be used for the inline path.
    mock_openai_client.chat.completions.create = AsyncMock(
        side_effect=AssertionError("Chat Completions should not run for inline search")
    )

    chat_log = ChatLog(hass=hass, conversation_id="conv-inline")
    chat_log.llm_api = _mock_llm_api(hass, tool)
    chat_log.async_add_user_content(
        conversation.UserContent(content="Turn on the light")
    )

    await entity._async_handle_chat_log(  # noqa: SLF001
        chat_log,
        model="grok-4.3-latest",
        options={
            CONF_CHAT_MODEL: "grok-4.3-latest",
            CONF_FALLBACK_MODEL: "",
            CONF_LIVE_SEARCH: "full",
            CONF_LIVE_SEARCH_STRATEGY: LIVE_SEARCH_STRATEGY_INLINE,
        },
        messages=[
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "Turn on the light"},
        ],
        agent_id=entity.entity_id,
        service="conversation",
        fallback_model="",
        inline_live_search="full",
        show_citations=False,
        search_filters={},
    )

    assert tool.calls == [{"action": "turn_on"}]
    assert mock_openai_client.responses.create.await_count == 2
    first_kwargs = mock_openai_client.responses.create.await_args_list[0].kwargs
    tool_types = {t.get("type") for t in first_kwargs["tools"]}
    tool_names = {t.get("name") for t in first_kwargs["tools"] if t.get("name")}
    assert "web_search" in tool_types
    assert "x_search" in tool_types
    assert "test_light" in tool_names
    # Follow-up continues with previous_response_id + function_call_output
    second_kwargs = mock_openai_client.responses.create.await_args_list[1].kwargs
    assert second_kwargs["previous_response_id"] == "resp_a"
    assert second_kwargs["input"][0]["type"] == "function_call_output"
    assert any(
        isinstance(c, conversation.AssistantContent) and c.content == "Light is on."
        for c in chat_log.content
    )


async def test_inline_search_only_no_ha_tools(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_openai_client: MagicMock,
) -> None:
    """Inline with no HA tools still attaches search tools only."""
    entity = _conversation_entity(hass, mock_config_entry)
    mock_openai_client.responses.create = AsyncMock(
        return_value=_responses_payload(text="Score is 3-1.")
    )

    chat_log = ChatLog(hass=hass, conversation_id="conv-inline-search-only")
    chat_log.async_add_user_content(
        conversation.UserContent(content="Latest score?")
    )
    await entity._async_handle_chat_log(  # noqa: SLF001
        chat_log,
        model="grok-4.3-latest",
        options={CONF_CHAT_MODEL: "grok-4.3-latest", CONF_FALLBACK_MODEL: ""},
        messages=[
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "Latest score?"},
        ],
        agent_id=entity.entity_id,
        service="conversation",
        fallback_model="",
        inline_live_search="web",
        show_citations=False,
        search_filters={},
    )

    kwargs = mock_openai_client.responses.create.await_args.kwargs
    assert kwargs["tools"] == [{"type": "web_search"}]
    assert any(
        isinstance(c, conversation.AssistantContent) and c.content == "Score is 3-1."
        for c in chat_log.content
    )


async def test_presearch_default_still_uses_chat_completions(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_openai_client: MagicMock,
) -> None:
    """Without inline_live_search, the classic Chat Completions loop runs."""
    entity = _conversation_entity(hass, mock_config_entry)
    mock_openai_client.chat.completions.create = _streaming_create_mock(
        [_completion_response("Hello from chat.")]
    )
    mock_openai_client.responses.create = AsyncMock(
        side_effect=AssertionError("Responses should not run without inline search")
    )

    chat_log = ChatLog(hass=hass, conversation_id="conv-presearch-default")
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

    assert mock_openai_client.chat.completions.create.await_count == 1
    assert mock_openai_client.responses.create.await_count == 0


async def test_conversation_inline_option_skips_presearch(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_openai_client: MagicMock,
) -> None:
    """Conversation agent with strategy=inline skips the pre-search brief path."""
    from unittest.mock import patch

    hass.config_entries.async_update_entry(
        mock_config_entry,
        options={
            **dict(mock_config_entry.options),
            CONF_LIVE_SEARCH: "web",
            CONF_LIVE_SEARCH_STRATEGY: LIVE_SEARCH_STRATEGY_INLINE,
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

    mock_openai_client.responses.create = AsyncMock(
        return_value=_responses_payload(text="Inline answered.")
    )
    mock_openai_client.chat.completions.create = AsyncMock(
        side_effect=AssertionError("presearch chat loop must not run")
    )

    entity = _conversation_entity(hass, mock_config_entry)
    chat_log = ChatLog(hass=hass, conversation_id="conv-inline-agent")
    user_input = conversation.ConversationInput(
        text="What is the latest news?",
        context=Context(),
        conversation_id="conv-inline-agent",
        device_id=None,
        satellite_id=None,
        language="en",
        agent_id=entity.entity_id,
    )
    result = await entity._async_handle_message_inner(user_input, chat_log)  # noqa: SLF001
    speech = result.response.speech.get("plain", {}).get("speech") or ""
    assert "Inline answered" in speech
    assert mock_openai_client.responses.create.await_count >= 1
    first = mock_openai_client.responses.create.await_args_list[0].kwargs
    assert any(t.get("type") == "web_search" for t in first.get("tools") or [])
    # Heuristic presearch would have called responses once for search-only then
    # chat completions; inline must not touch chat.completions.
    assert mock_openai_client.chat.completions.create.await_count == 0


async def test_old_config_missing_strategy_is_presearch() -> None:
    """Entries that never stored live_search_strategy stay on presearch."""
    assert (
        normalize_live_search_strategy(None) == LIVE_SEARCH_STRATEGY_PRESEARCH
    )
