"""Tests for opt-in xAI code_interpreter server tool."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from homeassistant.components import conversation
from homeassistant.components.conversation.chat_log import ChatLog
from homeassistant.core import HomeAssistant
from homeassistant.helpers import llm
from pytest_homeassistant_custom_component.common import MockConfigEntry

from custom_components.grok_conversation.api_helpers import (
    CODE_INTERPRETER_INCLUDE_OUTPUTS,
    CODE_INTERPRETER_TOOL_TYPE,
    code_interpreter_tool,
    estimate_code_interpreter_cost_usd,
    extract_code_execution_call_count,
    extract_code_interpreter_outputs,
    extract_server_side_tool_usage,
    extract_usage_cost_usd,
    format_code_interpreter_output_text,
)
from custom_components.grok_conversation.const import (
    CODE_INTERPRETER_USD_PER_CALL,
    CONF_CHAT_MODEL,
    CONF_CODE_INTERPRETER,
    CONF_FALLBACK_MODEL,
    CONF_LIVE_SEARCH,
    CONF_LIVE_SEARCH_STRATEGY,
    LIVE_SEARCH_STRATEGY_INLINE,
)
from custom_components.grok_conversation.usage import UsageTracker

from test_conversation import (
    _RecordingTool,
    _conversation_entity,
    _mock_llm_api,
)
from test_inline_search import _responses_payload


def test_code_interpreter_tool_shape() -> None:
    """Documented Responses API tool type is code_interpreter."""
    assert code_interpreter_tool() == {"type": CODE_INTERPRETER_TOOL_TYPE}
    assert CODE_INTERPRETER_INCLUDE_OUTPUTS == "code_interpreter_call.outputs"


def test_extract_code_interpreter_outputs_and_format() -> None:
    """code_interpreter_call outputs (with include) format as readable text."""
    logs = json.dumps(
        {
            "stdout": "42\n",
            "stderr": "",
            "exit_code": 0,
            "command_timed_out": False,
        }
    )
    response = MagicMock()
    response.output = [
        SimpleNamespace(
            type="code_interpreter_call",
            id="ci_1",
            status="completed",
            code="print(6*7)",
            outputs=[{"type": "logs", "logs": logs}],
            model_dump=None,
        ),
        SimpleNamespace(type="message", role="assistant", content=[]),
    ]
    # Disable model_dump path
    response.output[0].model_dump = None

    calls = extract_code_interpreter_outputs(response)
    assert len(calls) == 1
    assert calls[0]["type"] == "code_interpreter_call"
    assert calls[0]["code"] == "print(6*7)"

    text = format_code_interpreter_output_text(response)
    assert "Code execution result:" in text
    assert "print(6*7)" in text
    assert "42" in text


def test_extract_code_execution_usage_and_cost() -> None:
    """server_side_tool_usage + cost_in_usd_ticks are parsed."""
    response = MagicMock()
    response.server_side_tool_usage = {"SERVER_SIDE_TOOL_CODE_EXECUTION": 2}
    response.usage = SimpleNamespace(
        input_tokens=10,
        output_tokens=5,
        cost_in_usd_ticks=50_000_000,  # $0.005 at 1e10 ticks/$
    )
    response.output = []

    assert extract_server_side_tool_usage(response)[
        "SERVER_SIDE_TOOL_CODE_EXECUTION"
    ] == 2
    assert extract_code_execution_call_count(response) == 2
    assert estimate_code_interpreter_cost_usd(response) == pytest.approx(
        2 * CODE_INTERPRETER_USD_PER_CALL
    )
    assert extract_usage_cost_usd(response) == pytest.approx(0.005)


@pytest.mark.asyncio
async def test_usage_tracker_records_extra_tool_cost(hass: HomeAssistant) -> None:
    """extra_cost_usd from code_interpreter is added to the estimate."""
    tracker = UsageTracker(hass, "entry-ci")
    await tracker.async_record(
        model="grok-4.3",
        prompt_tokens=0,
        completion_tokens=0,
        extra_cost_usd=CODE_INTERPRETER_USD_PER_CALL,
    )
    assert tracker.snapshot.estimated_cost_usd == pytest.approx(
        CODE_INTERPRETER_USD_PER_CALL
    )


async def test_code_interpreter_with_ha_tools(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_openai_client: MagicMock,
) -> None:
    """Opt-in code_interpreter attaches beside HA function tools on Responses."""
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
            _responses_payload(text="Done.", response_id="resp_b"),
        ]
    )
    mock_openai_client.chat.completions.create = AsyncMock(
        side_effect=AssertionError("Chat Completions must not run")
    )

    chat_log = ChatLog(hass=hass, conversation_id="conv-ci")
    chat_log.llm_api = _mock_llm_api(hass, tool)
    chat_log.async_add_user_content(
        conversation.UserContent(content="Compute then turn on the light")
    )

    await entity._async_handle_chat_log(  # noqa: SLF001
        chat_log,
        model="grok-4.3-latest",
        options={
            CONF_CHAT_MODEL: "grok-4.3-latest",
            CONF_FALLBACK_MODEL: "",
            CONF_CODE_INTERPRETER: True,
            CONF_LIVE_SEARCH: "off",
        },
        messages=[
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "Compute then turn on the light"},
        ],
        agent_id=entity.entity_id,
        service="conversation",
        fallback_model="",
        code_interpreter=True,
        show_citations=False,
        search_filters={},
    )

    assert tool.calls == [{"action": "turn_on"}]
    first_kwargs = mock_openai_client.responses.create.await_args_list[0].kwargs
    tool_types = {t.get("type") for t in first_kwargs["tools"]}
    assert "code_interpreter" in tool_types
    assert "test_light" in {
        t.get("name") for t in first_kwargs["tools"] if t.get("name")
    }
    assert first_kwargs.get("include") == [CODE_INTERPRETER_INCLUDE_OUTPUTS]


async def test_code_interpreter_with_inline_search(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_openai_client: MagicMock,
) -> None:
    """code_interpreter sits beside web_search/x_search in the same loop."""
    entity = _conversation_entity(hass, mock_config_entry)
    mock_openai_client.responses.create = AsyncMock(
        return_value=_responses_payload(text="Answer with calc.")
    )
    mock_openai_client.chat.completions.create = AsyncMock(
        side_effect=AssertionError("Chat Completions must not run")
    )

    chat_log = ChatLog(hass=hass, conversation_id="conv-ci-search")
    chat_log.async_add_user_content(conversation.UserContent(content="Calc + search"))

    await entity._async_handle_chat_log(  # noqa: SLF001
        chat_log,
        model="grok-4.3-latest",
        options={
            CONF_CHAT_MODEL: "grok-4.3-latest",
            CONF_FALLBACK_MODEL: "",
            CONF_CODE_INTERPRETER: True,
            CONF_LIVE_SEARCH: "full",
            CONF_LIVE_SEARCH_STRATEGY: LIVE_SEARCH_STRATEGY_INLINE,
        },
        messages=[{"role": "user", "content": "Calc + search"}],
        agent_id=entity.entity_id,
        service="conversation",
        fallback_model="",
        inline_live_search="full",
        code_interpreter=True,
        show_citations=False,
        search_filters={},
    )

    kwargs = mock_openai_client.responses.create.await_args.kwargs
    tool_types = {t.get("type") for t in kwargs["tools"]}
    assert tool_types >= {"web_search", "x_search", "code_interpreter"}
    assert kwargs.get("include") == [CODE_INTERPRETER_INCLUDE_OUTPUTS]


def test_extract_code_execution_counts_completed_only() -> None:
    """Failed code_interpreter_call items are not billed."""
    response = MagicMock()
    response.server_side_tool_usage = None
    response.usage = None
    response.output = [
        SimpleNamespace(type="code_interpreter_call", status="completed"),
        SimpleNamespace(type="code_interpreter_call", status="failed"),
        SimpleNamespace(type="code_interpreter_call", status="incomplete"),
        {"type": "code_interpreter_call", "status": "completed"},
    ]
    assert extract_code_execution_call_count(response) == 2
    assert estimate_code_interpreter_cost_usd(response) == pytest.approx(
        2 * CODE_INTERPRETER_USD_PER_CALL
    )


def test_responses_replay_scopes_code_outputs_to_ci_items() -> None:
    """code/outputs whitelist applies only to code_interpreter_call."""
    from custom_components.grok_conversation.api_helpers import (
        responses_output_item_to_input,
    )

    search = SimpleNamespace(
        type="web_search_call",
        id="ws_1",
        status="completed",
        code="should_not_appear",
        outputs=[{"type": "logs", "logs": "nope"}],
        model_dump=None,
    )
    ci = SimpleNamespace(
        type="code_interpreter_call",
        id="ci_1",
        status="completed",
        code="print(1)",
        outputs=[{"type": "logs", "logs": "1"}],
        model_dump=None,
    )
    search_payload = responses_output_item_to_input(search)
    ci_payload = responses_output_item_to_input(ci)
    assert search_payload is not None
    assert "code" not in search_payload
    assert "outputs" not in search_payload
    assert ci_payload is not None
    assert ci_payload["code"] == "print(1)"
    assert ci_payload["outputs"] == [{"type": "logs", "logs": "1"}]


async def test_inline_search_cost_unchanged_when_code_interpreter_off(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_openai_client: MagicMock,
) -> None:
    """Regression: cost_in_usd_ticks must not inflate cost when CI is off."""
    from custom_components.grok_conversation.const import (
        DEFAULT_INPUT_PRICE_PER_M,
        DEFAULT_OUTPUT_PRICE_PER_M,
        DOMAIN,
    )

    entity = _conversation_entity(hass, mock_config_entry)
    response = _responses_payload(
        text="Search answer.",
        prompt_tokens=10,
        completion_tokens=5,
    )
    response.usage.cost_in_usd_ticks = 50_000_000  # $0.005
    mock_openai_client.responses.create = AsyncMock(return_value=response)
    mock_openai_client.chat.completions.create = AsyncMock(
        side_effect=AssertionError("Chat Completions must not run")
    )

    tracker = hass.data[DOMAIN][mock_config_entry.entry_id]["usage"]
    before = tracker.snapshot.estimated_cost_usd

    chat_log = ChatLog(hass=hass, conversation_id="conv-ci-off-cost")
    chat_log.async_add_user_content(conversation.UserContent(content="news?"))

    await entity._async_handle_chat_log(  # noqa: SLF001
        chat_log,
        model="grok-4.3-latest",
        options={
            CONF_CHAT_MODEL: "grok-4.3-latest",
            CONF_FALLBACK_MODEL: "",
            CONF_CODE_INTERPRETER: False,
            CONF_LIVE_SEARCH: "web",
            CONF_LIVE_SEARCH_STRATEGY: LIVE_SEARCH_STRATEGY_INLINE,
        },
        messages=[{"role": "user", "content": "news?"}],
        agent_id=entity.entity_id,
        service="conversation",
        fallback_model="",
        inline_live_search="web",
        code_interpreter=False,
        show_citations=False,
        search_filters={},
    )

    expected_token_cost = (10 / 1_000_000) * DEFAULT_INPUT_PRICE_PER_M + (
        5 / 1_000_000
    ) * DEFAULT_OUTPUT_PRICE_PER_M
    assert tracker.snapshot.estimated_cost_usd == pytest.approx(
        before + expected_token_cost
    )
    kwargs = mock_openai_client.responses.create.await_args.kwargs
    tool_types = {t.get("type") for t in kwargs["tools"]}
    assert tool_types == {"web_search"}
    assert kwargs.get("include") in (None, [])


async def test_code_interpreter_uses_provider_cost_when_ticks_present(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_openai_client: MagicMock,
) -> None:
    """When CI is on and ticks are present, estimated cost equals provider USD."""
    from custom_components.grok_conversation.const import DOMAIN

    entity = _conversation_entity(hass, mock_config_entry)
    response = _responses_payload(
        text="42",
        prompt_tokens=100,
        completion_tokens=20,
    )
    response.usage.cost_in_usd_ticks = 50_000_000  # $0.005
    response.server_side_tool_usage = {"SERVER_SIDE_TOOL_CODE_EXECUTION": 1}
    mock_openai_client.responses.create = AsyncMock(return_value=response)

    tracker = hass.data[DOMAIN][mock_config_entry.entry_id]["usage"]
    before = tracker.snapshot.estimated_cost_usd

    chat_log = ChatLog(hass=hass, conversation_id="conv-ci-ticks")
    chat_log.async_add_user_content(conversation.UserContent(content="calc"))

    await entity._async_handle_chat_log(  # noqa: SLF001
        chat_log,
        model="grok-4.3-latest",
        options={
            CONF_CHAT_MODEL: "grok-4.3-latest",
            CONF_FALLBACK_MODEL: "",
            CONF_CODE_INTERPRETER: True,
        },
        messages=[{"role": "user", "content": "calc"}],
        agent_id=entity.entity_id,
        service="conversation",
        fallback_model="",
        code_interpreter=True,
    )

    assert tracker.snapshot.estimated_cost_usd == pytest.approx(before + 0.005)


async def test_code_interpreter_multi_iteration_cost(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_openai_client: MagicMock,
) -> None:
    """Per-iteration CI fees accumulate across the Responses tool loop."""
    from custom_components.grok_conversation.const import DOMAIN

    tool = _RecordingTool()
    entity = _conversation_entity(hass, mock_config_entry)

    first = _responses_payload(
        function_calls=[
            {
                "call_id": "call_1",
                "name": "test_light",
                "arguments": '{"action":"turn_on"}',
            }
        ],
        response_id="resp_a",
        prompt_tokens=0,
        completion_tokens=0,
    )
    first.server_side_tool_usage = {"SERVER_SIDE_TOOL_CODE_EXECUTION": 1}
    first.usage.cost_in_usd_ticks = None
    second = _responses_payload(
        text="Done.",
        response_id="resp_b",
        prompt_tokens=0,
        completion_tokens=0,
    )
    second.server_side_tool_usage = {"SERVER_SIDE_TOOL_CODE_EXECUTION": 1}
    second.usage.cost_in_usd_ticks = None

    mock_openai_client.responses.create = AsyncMock(side_effect=[first, second])

    tracker = hass.data[DOMAIN][mock_config_entry.entry_id]["usage"]
    before = tracker.snapshot.estimated_cost_usd

    chat_log = ChatLog(hass=hass, conversation_id="conv-ci-multi")
    chat_log.llm_api = _mock_llm_api(hass, tool)
    chat_log.async_add_user_content(
        conversation.UserContent(content="Compute then turn on")
    )

    await entity._async_handle_chat_log(  # noqa: SLF001
        chat_log,
        model="grok-4.3-latest",
        options={
            CONF_CHAT_MODEL: "grok-4.3-latest",
            CONF_FALLBACK_MODEL: "",
            CONF_CODE_INTERPRETER: True,
        },
        messages=[{"role": "user", "content": "Compute then turn on"}],
        agent_id=entity.entity_id,
        service="conversation",
        fallback_model="",
        code_interpreter=True,
    )

    assert tool.calls == [{"action": "turn_on"}]
    assert tracker.snapshot.estimated_cost_usd == pytest.approx(
        before + 2 * CODE_INTERPRETER_USD_PER_CALL
    )


async def test_code_interpreter_surfaces_logs_when_no_message_text(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_openai_client: MagicMock,
) -> None:
    """When assistant text is empty, stdout from code_interpreter is delivered."""
    entity = _conversation_entity(hass, mock_config_entry)
    logs = json.dumps(
        {
            "stdout": "result=99\n",
            "stderr": "",
            "exit_code": 0,
            "command_timed_out": False,
        }
    )
    response = _responses_payload(text="", response_id="resp_ci")
    response.output = [
        SimpleNamespace(
            type="code_interpreter_call",
            id="ci_1",
            status="completed",
            code="print('result=99')",
            outputs=[{"type": "logs", "logs": logs}],
        )
    ]
    response.output_text = ""
    response.server_side_tool_usage = {"SERVER_SIDE_TOOL_CODE_EXECUTION": 1}
    response.usage = SimpleNamespace(
        input_tokens=20,
        output_tokens=10,
        cost_in_usd_ticks=None,
        prompt_tokens=None,
        completion_tokens=None,
    )

    mock_openai_client.responses.create = AsyncMock(return_value=response)
    mock_openai_client.chat.completions.create = AsyncMock(
        side_effect=AssertionError("Chat Completions must not run")
    )

    chat_log = ChatLog(hass=hass, conversation_id="conv-ci-logs")
    chat_log.async_add_user_content(conversation.UserContent(content="run code"))

    await entity._async_handle_chat_log(  # noqa: SLF001
        chat_log,
        model="grok-4.3-latest",
        options={
            CONF_CHAT_MODEL: "grok-4.3-latest",
            CONF_FALLBACK_MODEL: "",
            CONF_CODE_INTERPRETER: True,
        },
        messages=[{"role": "user", "content": "run code"}],
        agent_id=entity.entity_id,
        service="conversation",
        fallback_model="",
        code_interpreter=True,
    )

    assert any(
        isinstance(c, conversation.AssistantContent)
        and c.content
        and "result=99" in c.content
        for c in chat_log.content
    )
