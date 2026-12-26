"""Tests for opt-in Responses previous_response_id conversation memory."""

from __future__ import annotations

import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import openai
import pytest
from homeassistant.components import conversation
from homeassistant.components.conversation.chat_log import ChatLog
from homeassistant.core import HomeAssistant
from pytest_homeassistant_custom_component.common import MockConfigEntry

from custom_components.grok_conversation.api_helpers import _responses_create_args
from custom_components.grok_conversation.const import (
    CONF_CHAT_MODEL,
    CONF_FALLBACK_MODEL,
    CONF_LIVE_SEARCH,
    CONF_RESPONSE_MEMORY,
    DOMAIN,
)
from custom_components.grok_conversation.response_memory import (
    RESPONSE_MEMORY_TTL_SECONDS,
    ResponseMemoryStore,
    is_previous_response_rejected,
    latest_user_responses_input,
    responses_memory_fingerprint,
)

from test_conversation import _conversation_entity
from test_inline_search import _responses_payload


def test_store_ttl_and_fingerprint_invalidation() -> None:
    """Expired or fingerprint-mismatched ids are not returned."""
    store = ResponseMemoryStore(ttl_seconds=60)
    store.put("conv-1", "resp_a", "fp1")
    assert store.get("conv-1", "fp1") == "resp_a"
    assert store.get("conv-1", "fp2") is None
    assert store.get("conv-1", "fp1") is None  # cleared on mismatch

    store.put("conv-1", "resp_b", "fp1")
    entry = store._by_conversation["conv-1"]
    entry.expires_at = time.time() - 1
    assert store.get("conv-1", "fp1") is None


def test_fingerprint_changes_with_tools_or_instructions() -> None:
    """System prompt / tool set changes produce a new fingerprint."""
    base = responses_memory_fingerprint("You are helpful.", [{"type": "web_search"}])
    changed_prompt = responses_memory_fingerprint(
        "You are terse.", [{"type": "web_search"}]
    )
    changed_tools = responses_memory_fingerprint(
        "You are helpful.",
        [{"type": "function", "name": "test_light"}],
    )
    assert base != changed_prompt
    assert base != changed_tools
    assert RESPONSE_MEMORY_TTL_SECONDS == 30 * 24 * 60 * 60


def test_latest_user_responses_input() -> None:
    """Only the trailing user message is kept for follow-up turns."""
    items = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "hello"},
        {"role": "user", "content": "next"},
    ]
    assert latest_user_responses_input(items) == [{"role": "user", "content": "next"}]


def test_is_previous_response_rejected() -> None:
    """404 / previous_response_not_found style errors are detected."""
    err = openai.NotFoundError(
        message="Previous response not found",
        response=MagicMock(status_code=404, headers={}),
        body={"error": {"code": "previous_response_not_found"}},
    )
    assert is_previous_response_rejected(err)
    plain = openai.APIError(
        message="ok",
        request=MagicMock(),
        body=None,
    )
    assert not is_previous_response_rejected(plain)


def test_store_true_only_when_requested() -> None:
    """store is omitted unless explicitly passed."""
    base = _responses_create_args(
        model="grok-4.3",
        input_items=[{"role": "user", "content": "hi"}],
    )
    assert "store" not in base
    on = _responses_create_args(
        model="grok-4.3",
        input_items=[{"role": "user", "content": "hi"}],
        store=True,
    )
    assert on["store"] is True


async def test_response_memory_stores_and_chains(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_openai_client: MagicMock,
) -> None:
    """First turn stores id; second turn sends previous_response_id + new input."""
    entity = _conversation_entity(hass, mock_config_entry)
    store: ResponseMemoryStore = hass.data[DOMAIN][mock_config_entry.entry_id][
        "response_memory"
    ]

    mock_openai_client.responses.create = AsyncMock(
        side_effect=[
            _responses_payload(text="First answer.", response_id="resp_1"),
            _responses_payload(text="Second answer.", response_id="resp_2"),
        ]
    )
    mock_openai_client.chat.completions.create = AsyncMock(
        side_effect=AssertionError("Chat Completions must not run")
    )

    chat_log = ChatLog(hass=hass, conversation_id="conv-mem-1")
    chat_log.async_add_user_content(conversation.UserContent(content="Hello"))
    await entity._async_handle_chat_log(  # noqa: SLF001
        chat_log,
        model="grok-4.3-latest",
        options={
            CONF_CHAT_MODEL: "grok-4.3-latest",
            CONF_FALLBACK_MODEL: "",
            CONF_RESPONSE_MEMORY: True,
            CONF_LIVE_SEARCH: "off",
        },
        messages=[
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "Hello"},
        ],
        agent_id=entity.entity_id,
        service="conversation",
        fallback_model="",
        response_memory=True,
    )

    first_kwargs = mock_openai_client.responses.create.await_args_list[0].kwargs
    assert first_kwargs.get("store") is True
    assert first_kwargs.get("previous_response_id") is None
    assert store.get(
        "conv-mem-1",
        responses_memory_fingerprint(
            "You are helpful.", first_kwargs.get("tools")
        ),
    ) == "resp_1"

    chat_log2 = ChatLog(hass=hass, conversation_id="conv-mem-1")
    chat_log2.async_add_user_content(conversation.UserContent(content="Follow up"))
    await entity._async_handle_chat_log(  # noqa: SLF001
        chat_log2,
        model="grok-4.3-latest",
        options={
            CONF_CHAT_MODEL: "grok-4.3-latest",
            CONF_FALLBACK_MODEL: "",
            CONF_RESPONSE_MEMORY: True,
        },
        messages=[
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "First answer."},
            {"role": "user", "content": "Follow up"},
        ],
        agent_id=entity.entity_id,
        service="conversation",
        fallback_model="",
        response_memory=True,
    )

    second_kwargs = mock_openai_client.responses.create.await_args_list[1].kwargs
    assert second_kwargs.get("store") is True
    assert second_kwargs.get("previous_response_id") == "resp_1"
    assert second_kwargs["input"] == [{"role": "user", "content": "Follow up"}]
    assert second_kwargs.get("instructions") in (None, "")


async def test_response_memory_retries_full_history_on_reject(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_openai_client: MagicMock,
) -> None:
    """Rejected previous_response_id clears the store and retries once."""
    entity = _conversation_entity(hass, mock_config_entry)
    store: ResponseMemoryStore = hass.data[DOMAIN][mock_config_entry.entry_id][
        "response_memory"
    ]
    fp = responses_memory_fingerprint("You are helpful.", None)
    store.put("conv-mem-retry", "resp_stale", fp)

    rejected = openai.NotFoundError(
        message="Previous response with id 'resp_stale' not found.",
        response=MagicMock(status_code=404, headers={}),
        body={"error": {"code": "previous_response_not_found"}},
    )
    mock_openai_client.responses.create = AsyncMock(
        side_effect=[
            rejected,
            _responses_payload(text="Recovered.", response_id="resp_new"),
        ]
    )

    chat_log = ChatLog(hass=hass, conversation_id="conv-mem-retry")
    chat_log.async_add_user_content(conversation.UserContent(content="Again"))
    await entity._async_handle_chat_log(  # noqa: SLF001
        chat_log,
        model="grok-4.3-latest",
        options={
            CONF_CHAT_MODEL: "grok-4.3-latest",
            CONF_FALLBACK_MODEL: "",
            CONF_RESPONSE_MEMORY: True,
        },
        messages=[
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "Again"},
        ],
        agent_id=entity.entity_id,
        service="conversation",
        fallback_model="",
        response_memory=True,
    )

    assert mock_openai_client.responses.create.await_count == 2
    first = mock_openai_client.responses.create.await_args_list[0].kwargs
    second = mock_openai_client.responses.create.await_args_list[1].kwargs
    assert first.get("previous_response_id") == "resp_stale"
    assert second.get("previous_response_id") is None
    assert second.get("store") is True
    assert any(
        isinstance(i, dict) and i.get("role") == "user"
        for i in second["input"]
    )
    assert store.get("conv-mem-retry", fp) == "resp_new"


async def test_response_memory_off_omits_store(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_openai_client: MagicMock,
) -> None:
    """With the option off, Responses requests do not set store=true."""
    entity = _conversation_entity(hass, mock_config_entry)
    mock_openai_client.responses.create = AsyncMock(
        return_value=_responses_payload(text="Search.", response_id="resp_s")
    )

    chat_log = ChatLog(hass=hass, conversation_id="conv-mem-off")
    chat_log.async_add_user_content(conversation.UserContent(content="news?"))
    await entity._async_handle_chat_log(  # noqa: SLF001
        chat_log,
        model="grok-4.3-latest",
        options={
            CONF_CHAT_MODEL: "grok-4.3-latest",
            CONF_FALLBACK_MODEL: "",
            CONF_RESPONSE_MEMORY: False,
            CONF_LIVE_SEARCH: "web",
        },
        messages=[{"role": "user", "content": "news?"}],
        agent_id=entity.entity_id,
        service="conversation",
        fallback_model="",
        inline_live_search="web",
        response_memory=False,
    )

    kwargs = mock_openai_client.responses.create.await_args.kwargs
    assert "store" not in kwargs or kwargs.get("store") is None
    assert kwargs.get("previous_response_id") is None


async def test_response_memory_clears_when_prompt_changes(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_openai_client: MagicMock,
) -> None:
    """Changing the system prompt invalidates the stored id."""
    entity = _conversation_entity(hass, mock_config_entry)
    store: ResponseMemoryStore = hass.data[DOMAIN][mock_config_entry.entry_id][
        "response_memory"
    ]
    store.put(
        "conv-mem-fp",
        "resp_old",
        responses_memory_fingerprint("Old prompt.", None),
    )

    mock_openai_client.responses.create = AsyncMock(
        return_value=_responses_payload(text="Fresh.", response_id="resp_fresh")
    )

    chat_log = ChatLog(hass=hass, conversation_id="conv-mem-fp")
    chat_log.async_add_user_content(conversation.UserContent(content="Hi"))
    await entity._async_handle_chat_log(  # noqa: SLF001
        chat_log,
        model="grok-4.3-latest",
        options={
            CONF_CHAT_MODEL: "grok-4.3-latest",
            CONF_FALLBACK_MODEL: "",
            CONF_RESPONSE_MEMORY: True,
        },
        messages=[
            {"role": "system", "content": "New prompt."},
            {"role": "user", "content": "Hi"},
        ],
        agent_id=entity.entity_id,
        service="conversation",
        fallback_model="",
        response_memory=True,
    )

    kwargs = mock_openai_client.responses.create.await_args.kwargs
    assert kwargs.get("previous_response_id") is None
    assert kwargs.get("store") is True
