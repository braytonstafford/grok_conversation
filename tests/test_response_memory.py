"""Tests for opt-in Responses previous_response_id conversation memory."""

from __future__ import annotations

import time
from unittest.mock import AsyncMock, MagicMock

import openai
import pytest
from homeassistant.components import conversation
from homeassistant.components.conversation.chat_log import ChatLog
from homeassistant.core import HomeAssistant
from ha_testing import MockConfigEntry

from custom_components.grok_conversation.api_helpers import (
    _responses_create_args,
    chat_messages_to_responses_input,
)
from custom_components.grok_conversation.const import (
    CONF_CHAT_MODEL,
    CONF_FALLBACK_MODEL,
    CONF_LIVE_SEARCH,
    CONF_RESPONSE_MEMORY,
    DOMAIN,
)
from custom_components.grok_conversation.response_memory import (
    RESPONSE_MEMORY_MAX_ENTRIES,
    RESPONSE_MEMORY_TTL_SECONDS,
    ResponseMemoryStore,
    is_previous_response_rejected,
    latest_user_responses_input,
    memory_store_key,
    responses_memory_fingerprint,
    strip_volatile_home_context,
)

from test_conversation import _conversation_entity
from test_inline_search import _responses_payload


def test_store_truthy_when_empty() -> None:
    """Empty store must remain truthy so ``if store`` checks work."""
    store = ResponseMemoryStore()
    assert len(store) == 0
    assert store  # __bool__


def test_store_ttl_and_fingerprint_invalidation() -> None:
    """Expired or fingerprint-mismatched ids are not returned."""
    store = ResponseMemoryStore(ttl_seconds=60)
    store.put("conv-1", "resp_a", "fp1", subentry_id="sub_a")
    assert store.get("conv-1", "fp1", subentry_id="sub_a") == "resp_a"
    assert store.get("conv-1", "fp2", subentry_id="sub_a") is None
    assert store.get("conv-1", "fp1", subentry_id="sub_a") is None  # cleared

    store.put("conv-1", "resp_b", "fp1", subentry_id="sub_a")
    entry = store._by_key[memory_store_key("sub_a", "conv-1")]
    entry.expires_at = time.time() - 1
    assert store.get("conv-1", "fp1", subentry_id="sub_a") is None


def test_store_subentry_isolation() -> None:
    """Subentries on the same parent do not share conversation memory keys."""
    store = ResponseMemoryStore(ttl_seconds=60)
    store.put("conv-shared", "resp_a", "fp", subentry_id="sub_1")
    store.put("conv-shared", "resp_b", "fp", subentry_id="sub_2")
    assert store.get("conv-shared", "fp", subentry_id="sub_1") == "resp_a"
    assert store.get("conv-shared", "fp", subentry_id="sub_2") == "resp_b"
    store.clear("conv-shared", subentry_id="sub_1")
    assert store.get("conv-shared", "fp", subentry_id="sub_1") is None
    assert store.get("conv-shared", "fp", subentry_id="sub_2") == "resp_b"


def test_store_lru_and_expired_sweep_on_put() -> None:
    """put() sweeps expired entries and evicts LRU when over the cap."""
    store = ResponseMemoryStore(ttl_seconds=60, max_entries=3)
    store.put("c1", "r1", "fp", subentry_id="s")
    store.put("c2", "r2", "fp", subentry_id="s")
    store.put("c3", "r3", "fp", subentry_id="s")
    assert len(store) == 3
    assert store.get("c1", "fp", subentry_id="s") == "r1"  # LRU touch
    store.put("c4", "r4", "fp", subentry_id="s")
    assert len(store) == 3
    assert store.get("c2", "fp", subentry_id="s") is None
    assert store.get("c1", "fp", subentry_id="s") == "r1"

    tiny = ResponseMemoryStore(ttl_seconds=0.01, max_entries=100)
    for i in range(20):
        tiny.put(f"e{i}", f"r{i}", "fp", subentry_id="s")
    time.sleep(0.02)
    tiny.put("fresh", "rf", "fp", subentry_id="s")
    assert len(tiny) == 1
    assert tiny.get("fresh", "fp", subentry_id="s") == "rf"
    assert RESPONSE_MEMORY_MAX_ENTRIES == 500


def test_fingerprint_includes_model_and_full_tools() -> None:
    """Model and full tool specs (not just type/name) change the fingerprint."""
    tools_a = [{"type": "web_search", "allowed_domains": ["a.com"]}]
    tools_b = [{"type": "web_search", "allowed_domains": ["b.com"]}]
    base = responses_memory_fingerprint(
        "You are helpful.", tools_a, model="grok-4.3"
    )
    other_model = responses_memory_fingerprint(
        "You are helpful.", tools_a, model="grok-4.3-latest"
    )
    other_filters = responses_memory_fingerprint(
        "You are helpful.", tools_b, model="grok-4.3"
    )
    params_a = [
        {
            "type": "function",
            "name": "light",
            "parameters": {"type": "object", "properties": {"x": {"type": "string"}}},
        }
    ]
    params_b = [
        {
            "type": "function",
            "name": "light",
            "parameters": {"type": "object", "properties": {"y": {"type": "number"}}},
        }
    ]
    assert base != other_model
    assert base != other_filters
    assert responses_memory_fingerprint("p", params_a, model="m") != (
        responses_memory_fingerprint("p", params_b, model="m")
    )
    assert RESPONSE_MEMORY_TTL_SECONDS == 30 * 24 * 60 * 60


def test_strip_volatile_home_context_removes_time_presence_weather() -> None:
    """Only time / presence / weather lines are stripped (#85)."""
    raw = (
        "You are helpful.\n"
        "Home Assistant timezone: America/Chicago.\n"
        "Current local time: Wednesday 2026-12-30 19:01.\n"
        "Person presence: Brayton=home, Guest=not_home.\n"
        "Weather entity weather.home: cloudy, 42°F.\n"
        "Stay concise."
    )
    stripped = strip_volatile_home_context(raw)
    assert "Current local time:" not in stripped
    assert "Person presence:" not in stripped
    assert "Weather entity " not in stripped
    assert "You are helpful." in stripped
    assert "Home Assistant timezone: America/Chicago." in stripped
    assert "Stay concise." in stripped
    assert strip_volatile_home_context(None) == ""
    assert strip_volatile_home_context("") == ""


def test_fingerprint_ignores_volatile_home_context() -> None:
    """Minute/presence/weather changes alone keep the same fingerprint (#85)."""
    tools = [{"type": "web_search"}]
    t1 = (
        "You are helpful.\n"
        "Current local time: Wednesday 2026-12-30 19:01.\n"
        "Person presence: Brayton=home.\n"
        "Weather entity weather.home: cloudy, 42°F."
    )
    t2 = (
        "You are helpful.\n"
        "Current local time: Wednesday 2026-12-30 19:02.\n"
        "Person presence: Brayton=not_home.\n"
        "Weather entity weather.home: rainy, 40°F."
    )
    assert responses_memory_fingerprint(t1, tools, model="grok-4.3") == (
        responses_memory_fingerprint(t2, tools, model="grok-4.3")
    )
    # Stable prompt / location still invalidate.
    t3 = (
        "You are witty.\n"
        "Current local time: Wednesday 2026-12-30 19:02.\n"
    )
    assert responses_memory_fingerprint(t1, tools, model="grok-4.3") != (
        responses_memory_fingerprint(t3, tools, model="grok-4.3")
    )
    loc1 = "Home Assistant timezone: America/Chicago.\nCurrent local time: A."
    loc2 = "Home Assistant timezone: America/New_York.\nCurrent local time: B."
    assert responses_memory_fingerprint(loc1, None, model="m") != (
        responses_memory_fingerprint(loc2, None, model="m")
    )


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


def test_had_documents_entry_is_not_chainable() -> None:
    """Entries marked had_documents are cleared on get (no chaining)."""
    store = ResponseMemoryStore(ttl_seconds=60)
    store.put(
        "conv-doc",
        "resp_doc",
        "fp",
        subentry_id="s",
        had_documents=True,
    )
    assert store.get("conv-doc", "fp", subentry_id="s") is None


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
    sub_id = entity._response_memory_subentry_id()  # noqa: SLF001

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
    key = memory_store_key(sub_id, "conv-mem-1")
    assert key in store._by_key  # noqa: SLF001
    assert store._by_key[key].response_id == "resp_1"  # noqa: SLF001
    fp = store._by_key[key].fingerprint  # noqa: SLF001
    assert store.get("conv-mem-1", fp, subentry_id=sub_id) == "resp_1"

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
    # Stable prompt is resent so volatile home/time context can update (#85).
    assert second_kwargs.get("instructions") == "You are helpful."


async def test_response_memory_model_change_forces_full_replay(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_openai_client: MagicMock,
) -> None:
    """Model change (explicit or auto-routing) invalidates the stored chain."""
    entity = _conversation_entity(hass, mock_config_entry)

    mock_openai_client.responses.create = AsyncMock(
        side_effect=[
            _responses_payload(text="First.", response_id="resp_m1"),
            _responses_payload(text="Second.", response_id="resp_m2"),
        ]
    )

    chat_log = ChatLog(hass=hass, conversation_id="conv-mem-model")
    chat_log.async_add_user_content(conversation.UserContent(content="Hello"))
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
            {"role": "user", "content": "Hello"},
        ],
        agent_id=entity.entity_id,
        service="conversation",
        fallback_model="",
        response_memory=True,
    )

    chat_log2 = ChatLog(hass=hass, conversation_id="conv-mem-model")
    chat_log2.async_add_user_content(conversation.UserContent(content="Follow"))
    await entity._async_handle_chat_log(  # noqa: SLF001
        chat_log2,
        model="grok-4.3",
        options={
            CONF_CHAT_MODEL: "grok-4.3",
            CONF_FALLBACK_MODEL: "",
            CONF_RESPONSE_MEMORY: True,
        },
        messages=[
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "First."},
            {"role": "user", "content": "Follow"},
        ],
        agent_id=entity.entity_id,
        service="conversation",
        fallback_model="",
        response_memory=True,
    )

    second = mock_openai_client.responses.create.await_args_list[1].kwargs
    assert second.get("previous_response_id") is None
    assert second.get("store") is True
    roles = [i.get("role") for i in second["input"] if isinstance(i, dict)]
    assert "user" in roles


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
    sub_id = entity._response_memory_subentry_id()  # noqa: SLF001
    messages = [
        {"role": "system", "content": "You are helpful."},
        {"role": "user", "content": "Again"},
    ]
    _, instructions = chat_messages_to_responses_input(messages)
    fp = responses_memory_fingerprint(
        instructions, None, model="grok-4.3-latest"
    )
    store.put("conv-mem-retry", "resp_stale", fp, subentry_id=sub_id)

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
        messages=messages,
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
    assert store.get("conv-mem-retry", fp, subentry_id=sub_id) == "resp_new"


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
    sub_id = entity._response_memory_subentry_id()  # noqa: SLF001
    store.put(
        "conv-mem-fp",
        "resp_old",
        responses_memory_fingerprint(
            "Old prompt.", None, model="grok-4.3-latest"
        ),
        subentry_id=sub_id,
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


async def test_response_memory_document_turn_does_not_chain(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_openai_client: MagicMock,
) -> None:
    """After a document/PDF turn, the next turn does a full replay (no chain)."""
    entity = _conversation_entity(hass, mock_config_entry)
    store: ResponseMemoryStore = hass.data[DOMAIN][mock_config_entry.entry_id][
        "response_memory"
    ]
    sub_id = entity._response_memory_subentry_id()  # noqa: SLF001

    mock_openai_client.responses.create = AsyncMock(
        side_effect=[
            _responses_payload(text="Doc summary.", response_id="resp_doc"),
            _responses_payload(text="Follow-up.", response_id="resp_after"),
        ]
    )

    messages = [
        {"role": "system", "content": "You are helpful."},
        {"role": "user", "content": "Summarize"},
    ]
    _, instructions = chat_messages_to_responses_input(messages)
    fp = responses_memory_fingerprint(
        instructions, None, model="grok-4.3-latest"
    )
    store.put("conv-mem-doc", "resp_prior", fp, subentry_id=sub_id)

    chat_log = ChatLog(hass=hass, conversation_id="conv-mem-doc")
    chat_log.async_add_user_content(conversation.UserContent(content="Summarize"))
    await entity._async_responses_inline_search_loop(  # noqa: SLF001
        chat_log=chat_log,
        messages=messages,
        model="grok-4.3-latest",
        options={
            CONF_CHAT_MODEL: "grok-4.3-latest",
            CONF_FALLBACK_MODEL: "",
            CONF_RESPONSE_MEMORY: True,
        },
        client=mock_openai_client,
        agent_id=entity.entity_id,
        service="conversation",
        live_search="off",
        show_citations=False,
        search_filters={},
        attachment_parts=[{"type": "input_file", "file_id": "file_abc"}],
        max_iterations=5,
        response_memory=True,
    )

    assert store.get("conv-mem-doc", fp, subentry_id=sub_id) is None

    chat_log2 = ChatLog(hass=hass, conversation_id="conv-mem-doc")
    chat_log2.async_add_user_content(conversation.UserContent(content="And profit?"))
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
            {"role": "user", "content": "And profit?"},
        ],
        agent_id=entity.entity_id,
        service="conversation",
        fallback_model="",
        response_memory=True,
    )

    follow = mock_openai_client.responses.create.await_args_list[-1].kwargs
    assert follow.get("previous_response_id") is None
    assert follow.get("store") is True


def _home_context_system(minute: int, *, presence: str = "home") -> str:
    """Build a system prompt with volatile home-context lines."""
    return (
        "You are helpful.\n"
        "Home Assistant timezone: America/Chicago.\n"
        f"Current local time: Wednesday 2026-12-30 19:{minute:02d}.\n"
        f"Person presence: Brayton={presence}.\n"
        f"Weather entity weather.home: cloudy, {40 + minute}°F."
    )


async def test_response_memory_survives_home_context_change(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_openai_client: MagicMock,
) -> None:
    """Time/presence/weather changes alone keep previous_response_id (#85 AC-1)."""
    entity = _conversation_entity(hass, mock_config_entry)

    mock_openai_client.responses.create = AsyncMock(
        side_effect=[
            _responses_payload(text="First.", response_id="resp_ctx1"),
            _responses_payload(text="Second.", response_id="resp_ctx2"),
        ]
    )

    sys1 = _home_context_system(1, presence="home")
    chat_log = ChatLog(hass=hass, conversation_id="conv-mem-ctx")
    chat_log.async_add_user_content(conversation.UserContent(content="Hello"))
    await entity._async_handle_chat_log(  # noqa: SLF001
        chat_log,
        model="grok-4.3-latest",
        options={
            CONF_CHAT_MODEL: "grok-4.3-latest",
            CONF_FALLBACK_MODEL: "",
            CONF_RESPONSE_MEMORY: True,
        },
        messages=[
            {"role": "system", "content": sys1},
            {"role": "user", "content": "Hello"},
        ],
        agent_id=entity.entity_id,
        service="conversation",
        fallback_model="",
        response_memory=True,
    )

    sys2 = _home_context_system(2, presence="not_home")
    assert responses_memory_fingerprint(
        sys1, None, model="grok-4.3-latest"
    ) == responses_memory_fingerprint(sys2, None, model="grok-4.3-latest")

    chat_log2 = ChatLog(hass=hass, conversation_id="conv-mem-ctx")
    chat_log2.async_add_user_content(conversation.UserContent(content="What time?"))
    await entity._async_handle_chat_log(  # noqa: SLF001
        chat_log2,
        model="grok-4.3-latest",
        options={
            CONF_CHAT_MODEL: "grok-4.3-latest",
            CONF_FALLBACK_MODEL: "",
            CONF_RESPONSE_MEMORY: True,
        },
        messages=[
            {"role": "system", "content": sys2},
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "First."},
            {"role": "user", "content": "What time?"},
        ],
        agent_id=entity.entity_id,
        service="conversation",
        fallback_model="",
        response_memory=True,
    )

    second = mock_openai_client.responses.create.await_args_list[1].kwargs
    assert second.get("previous_response_id") == "resp_ctx1"
    assert second.get("store") is True
    assert second["input"] == [{"role": "user", "content": "What time?"}]
    # Volatile context still reaches the model on the chained turn.
    instructions = second.get("instructions") or ""
    assert "Current local time: Wednesday 2026-12-30 19:02." in instructions
    assert "Person presence: Brayton=not_home." in instructions
    assert "Weather entity weather.home: cloudy, 42°F." in instructions
    assert "You are helpful." in instructions


async def test_response_memory_resets_when_stable_prompt_changes(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_openai_client: MagicMock,
) -> None:
    """Configured prompt change starts a new chain even with home context (#85 AC-2)."""
    entity = _conversation_entity(hass, mock_config_entry)
    store: ResponseMemoryStore = hass.data[DOMAIN][mock_config_entry.entry_id][
        "response_memory"
    ]
    sub_id = entity._response_memory_subentry_id()  # noqa: SLF001

    mock_openai_client.responses.create = AsyncMock(
        side_effect=[
            _responses_payload(text="A.", response_id="resp_stable1"),
            _responses_payload(text="B.", response_id="resp_stable2"),
        ]
    )

    sys_home = _home_context_system(5)
    chat_log = ChatLog(hass=hass, conversation_id="conv-mem-stable")
    chat_log.async_add_user_content(conversation.UserContent(content="Hi"))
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
            {"role": "system", "content": sys_home},
            {"role": "user", "content": "Hi"},
        ],
        agent_id=entity.entity_id,
        service="conversation",
        fallback_model="",
        response_memory=True,
    )
    assert store.get(
        "conv-mem-stable",
        responses_memory_fingerprint(
            sys_home, None, model="grok-4.3-latest"
        ),
        subentry_id=sub_id,
    ) == "resp_stable1"

    # Prompt change (stable portion) → full replay despite unchanged volatile lines.
    sys_new = sys_home.replace("You are helpful.", "You are a pirate.")
    chat_log2 = ChatLog(hass=hass, conversation_id="conv-mem-stable")
    chat_log2.async_add_user_content(conversation.UserContent(content="Again"))
    await entity._async_handle_chat_log(  # noqa: SLF001
        chat_log2,
        model="grok-4.3-latest",
        options={
            CONF_CHAT_MODEL: "grok-4.3-latest",
            CONF_FALLBACK_MODEL: "",
            CONF_RESPONSE_MEMORY: True,
            CONF_LIVE_SEARCH: "off",
        },
        messages=[
            {"role": "system", "content": sys_new},
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "A."},
            {"role": "user", "content": "Again"},
        ],
        agent_id=entity.entity_id,
        service="conversation",
        fallback_model="",
        response_memory=True,
    )
    prompt_kwargs = mock_openai_client.responses.create.await_args_list[1].kwargs
    assert prompt_kwargs.get("previous_response_id") is None
    assert prompt_kwargs.get("store") is True
    assert any(
        isinstance(i, dict) and i.get("role") == "user" and i.get("content") == "Hi"
        for i in prompt_kwargs["input"]
    )


async def test_response_memory_default_remains_off() -> None:
    """Server-side memory stays opt-in (#85 NG-1)."""
    from custom_components.grok_conversation.const import (
        RECOMMENDED_RESPONSE_MEMORY,
    )

    assert RECOMMENDED_RESPONSE_MEMORY is False

