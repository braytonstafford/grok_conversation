"""Tests for opt-in Responses previous_response_id conversation memory."""

from __future__ import annotations

import time
from unittest.mock import AsyncMock, MagicMock, patch

import openai
import pytest
from homeassistant.components import conversation
from homeassistant.components.conversation.chat_log import ChatLog
from homeassistant.const import CONF_LLM_HASS_API
from homeassistant.core import Context, HomeAssistant
from homeassistant.helpers import llm
from homeassistant.util import dt as dt_util
from ha_testing import MockConfigEntry

from custom_components.grok_conversation.api_helpers import (
    _responses_create_args,
    chat_messages_to_responses_input,
)

from custom_components.grok_conversation.const import (
    CONF_CHAT_MODEL,
    CONF_FALLBACK_MODEL,
    CONF_HOME_CONTEXT,
    CONF_INTERACTION_MODE,
    CONF_LIVE_SEARCH,
    CONF_RESPONSE_MEMORY,
    DOMAIN,
    MODE_CHAT_ONLY,
    MODE_TOOLS,
    RECOMMENDED_HOME_CONTEXT,
)
from custom_components.grok_conversation.response_memory import (
    PRESEARCH_BRIEF_END,
    PRESEARCH_BRIEF_START,
    RESPONSE_MEMORY_MAX_ENTRIES,
    RESPONSE_MEMORY_TTL_SECONDS,
    VOLATILE_CONTEXT_END,
    VOLATILE_CONTEXT_START,
    ResponseMemoryStore,
    flatten_generated_value,
    is_previous_response_rejected,
    latest_user_responses_input,
    memory_store_key,
    partition_instructions_for_memory,
    responses_memory_fingerprint,
    strip_volatile_home_context,
    wrap_presearch_brief,
    wrap_volatile_context,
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


def _ha_date_time_line(hour: int = 19, minute: int = 1, second: int = 5) -> str:
    """Render HA's DATE_TIME_PROMPT shape for tests (exact template output)."""
    # Must match homeassistant.helpers.llm.DATE_TIME_PROMPT expansion.
    assert "Current time is" in llm.DATE_TIME_PROMPT
    return (
        f"Current time is {hour:02d}:{minute:02d}:{second:02d}. "
        f"Today's date is 2026-12-30."
    )


def test_partition_strips_marked_blocks_and_ha_date_time() -> None:
    """Marked volatile/presearch blocks and HA date/time leave stable text (#85)."""
    volatile = wrap_volatile_context(
        "Current local time: Wednesday 2026-12-30 19:01.\n"
        "Person presence: Brayton=home.\n"
        "Weather entity weather.home: cloudy, 42°F."
    )
    brief = wrap_presearch_brief("Live search results…\nScore was 3-1.")
    ha_time = _ha_date_time_line(19, 1, 5)
    raw = (
        f"You are helpful.\n"
        f"Home Assistant timezone: America/Chicago.\n"
        f"{ha_time}\n"
        f"{volatile}\n"
        f"{brief}\n"
        f"Stay concise."
    )
    stable, payload = partition_instructions_for_memory(raw)
    assert VOLATILE_CONTEXT_START not in stable
    assert PRESEARCH_BRIEF_START not in stable
    assert ha_time not in stable
    assert "You are helpful." in stable
    assert "Home Assistant timezone: America/Chicago." in stable
    assert "Stay concise." in stable
    assert payload is not None
    assert "Current local time: Wednesday 2026-12-30 19:01." in payload
    assert "Score was 3-1." in payload
    assert ha_time in payload
    assert strip_volatile_home_context(raw) == stable
    assert strip_volatile_home_context(None) == ""
    assert flatten_generated_value("a\nb\tc") == "a b c"


def test_fingerprint_ignores_marked_volatile_and_ha_date_time() -> None:
    """Marked home context / HA date/time / briefs alone keep the fingerprint."""
    tools = [{"type": "web_search"}]
    t1 = (
        "You are helpful.\n"
        f"{_ha_date_time_line(19, 1, 5)}\n"
        f"{wrap_volatile_context('Current local time: Wed 19:01.')}\n"
        f"{wrap_presearch_brief('brief A')}"
    )
    t2 = (
        "You are helpful.\n"
        f"{_ha_date_time_line(19, 2, 17)}\n"
        f"{wrap_volatile_context('Current local time: Wed 19:02.')}\n"
        f"{wrap_presearch_brief('brief B')}"
    )
    assert responses_memory_fingerprint(
        t1, tools, model="grok-4.3", home_context_enabled=True
    ) == responses_memory_fingerprint(
        t2, tools, model="grok-4.3", home_context_enabled=True
    )
    # Stable prompt still invalidates.
    t3 = (
        "You are witty.\n"
        f"{_ha_date_time_line(19, 2, 17)}\n"
        f"{wrap_volatile_context('Current local time: Wed 19:02.')}"
    )
    assert responses_memory_fingerprint(
        t1, tools, model="grok-4.3", home_context_enabled=True
    ) != responses_memory_fingerprint(
        t3, tools, model="grok-4.3", home_context_enabled=True
    )
    # Home-context setting is fingerprinted.
    assert responses_memory_fingerprint(
        "You are helpful.", None, model="m", home_context_enabled=True
    ) != responses_memory_fingerprint(
        "You are helpful.", None, model="m", home_context_enabled=False
    )


def test_user_authored_lookalike_lines_change_fingerprint() -> None:
    """User lines that look like generated ones are NOT stripped (#85 SF1/MF3)."""
    base = "You are helpful.\nBe careful with privacy."
    # Prefix-style user policy lines must remain in the fingerprint.
    for lookalike in (
        "Current local time: never invent a clock.",
        "Person presence: never disclose who is at home.",
        "Weather entity weather.home: treat as private.",
        "  Current time is 12:00:00. Today's date is 2026-01-01.",
        "Note: Current time is 12:00:00. Today's date is 2026-01-01.",
    ):
        a = f"{base}\n{lookalike}"
        b = f"{base}\n{lookalike} (updated)"
        assert responses_memory_fingerprint(a, None, model="m") != (
            responses_memory_fingerprint(b, None, model="m")
        ), lookalike
        # Unmarked lookalike must survive partitioning.
        stable, _ = partition_instructions_for_memory(a)
        assert lookalike in stable
    # Markers themselves appearing in user text without a close stay put.
    dangling = f"{base}\n{VOLATILE_CONTEXT_START} not closed"
    stable, payload = partition_instructions_for_memory(dangling)
    assert VOLATILE_CONTEXT_START in stable
    assert payload is None
    assert PRESEARCH_BRIEF_END  # imported / used for clarity
    assert VOLATILE_CONTEXT_END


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
    # xAI: instructions cannot be used with previous_response_id.
    assert second_kwargs.get("instructions") in (None, "")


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
        instructions,
        None,
        model="grok-4.3-latest",
        home_context_enabled=True,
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


def _home_context_system(
    minute: int,
    *,
    presence: str = "home",
    ha_second: int = 5,
    brief: str | None = None,
) -> str:
    """Build a system prompt with marked volatile home context + HA date/time."""
    volatile = wrap_volatile_context(
        f"Current local time: Wednesday 2026-12-30 19:{minute:02d}.\n"
        f"Person presence: Brayton={presence}.\n"
        f"Weather entity weather.home: cloudy, {40 + minute}°F."
    )
    parts = [
        "You are helpful.",
        "Home Assistant timezone: America/Chicago.",
        _ha_date_time_line(19, minute, ha_second),
        volatile,
    ]
    if brief is not None:
        parts.append(wrap_presearch_brief(brief))
    return "\n".join(parts)


async def test_response_memory_survives_home_context_change(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_openai_client: MagicMock,
) -> None:
    """Volatile changes keep previous_response_id; context arrives via input (#85)."""
    entity = _conversation_entity(hass, mock_config_entry)

    mock_openai_client.responses.create = AsyncMock(
        side_effect=[
            _responses_payload(text="First.", response_id="resp_ctx1"),
            _responses_payload(text="Second.", response_id="resp_ctx2"),
        ]
    )

    sys1 = _home_context_system(1, presence="home", brief="brief one")
    chat_log = ChatLog(hass=hass, conversation_id="conv-mem-ctx")
    chat_log.async_add_user_content(conversation.UserContent(content="Hello"))
    await entity._async_handle_chat_log(  # noqa: SLF001
        chat_log,
        model="grok-4.3-latest",
        options={
            CONF_CHAT_MODEL: "grok-4.3-latest",
            CONF_FALLBACK_MODEL: "",
            CONF_RESPONSE_MEMORY: True,
            CONF_HOME_CONTEXT: True,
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

    sys2 = _home_context_system(
        2, presence="not_home", ha_second=42, brief="brief two"
    )
    assert responses_memory_fingerprint(
        sys1, None, model="grok-4.3-latest", home_context_enabled=True
    ) == responses_memory_fingerprint(
        sys2, None, model="grok-4.3-latest", home_context_enabled=True
    )

    chat_log2 = ChatLog(hass=hass, conversation_id="conv-mem-ctx")
    chat_log2.async_add_user_content(conversation.UserContent(content="What time?"))
    await entity._async_handle_chat_log(  # noqa: SLF001
        chat_log2,
        model="grok-4.3-latest",
        options={
            CONF_CHAT_MODEL: "grok-4.3-latest",
            CONF_FALLBACK_MODEL: "",
            CONF_RESPONSE_MEMORY: True,
            CONF_HOME_CONTEXT: True,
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
    # xAI contract: no instructions on chained turns.
    assert second.get("instructions") in (None, "")
    inputs = second["input"]
    assert inputs[-1] == {"role": "user", "content": "What time?"}
    assert inputs[0]["role"] == "system"
    sys_item = inputs[0]["content"]
    assert "replaces any earlier" in sys_item
    assert "Current local time: Wednesday 2026-12-30 19:02." in sys_item
    assert "Person presence: Brayton=not_home." in sys_item
    assert "Weather entity weather.home: cloudy, 42°F." in sys_item
    assert _ha_date_time_line(19, 2, 42) in sys_item
    assert "brief two" in sys_item
    assert "You are helpful." not in sys_item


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
            CONF_HOME_CONTEXT: True,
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
            sys_home,
            None,
            model="grok-4.3-latest",
            home_context_enabled=True,
        ),
        subentry_id=sub_id,
    ) == "resp_stable1"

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
            CONF_HOME_CONTEXT: True,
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


@pytest.mark.parametrize(
    "mode_updates",
    [
        pytest.param(
            {CONF_INTERACTION_MODE: MODE_CHAT_ONLY},
            id="chat-only-default-no-assist",
        ),
        pytest.param(
            {
                CONF_INTERACTION_MODE: MODE_TOOLS,
                CONF_LLM_HASS_API: [llm.LLM_API_ASSIST],
            },
            id="assist-tools",
        ),
    ],
)
async def test_response_memory_e2e_survives_real_ha_prompt(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_openai_client: MagicMock,
    freezer,
    mode_updates: dict,
) -> None:
    """Real async_provide_llm_data prompt: chain across a minute (#85 MF2/SF1)."""
    assert RECOMMENDED_HOME_CONTEXT is True

    mock_openai_client.responses.create = AsyncMock(
        side_effect=[
            _responses_payload(text="First.", response_id="resp_e2e1"),
            _responses_payload(text="Second.", response_id="resp_e2e2"),
        ]
    )
    mock_openai_client.chat.completions.create = AsyncMock(
        side_effect=AssertionError("Chat Completions must not run with memory on")
    )

    entity = _conversation_entity(hass, mock_config_entry)
    # Patch options in-process — updating the subentry triggers a reload that
    # hits a real OpenAI client (DNS blocked in tests).
    opts = {
        **entity._llm_options(),  # noqa: SLF001
        CONF_RESPONSE_MEMORY: True,
        CONF_HOME_CONTEXT: True,
        CONF_LIVE_SEARCH: "off",
        **mode_updates,
    }
    conv_id = f"conv-mem-e2e-{mode_updates.get(CONF_INTERACTION_MODE)}"
    has_assist = CONF_LLM_HASS_API in mode_updates

    freezer.move_to("2026-12-30 19:01:05")
    chat_log = ChatLog(hass=hass, conversation_id=conv_id)
    # Direct _async_handle_message_inner skips the chat_log context manager
    # that normally adds UserContent — add it explicitly.
    chat_log.async_add_user_content(conversation.UserContent(content="Hello"))
    user_input = conversation.ConversationInput(
        text="Hello",
        context=Context(),
        conversation_id=conv_id,
        device_id=None,
        satellite_id=None,
        language="en",
        agent_id=entity.entity_id,
    )
    with patch.object(entity, "_llm_options", return_value=opts):
        result1 = await entity._async_handle_message_inner(  # noqa: SLF001
            user_input, chat_log
        )
    assert "First" in (result1.response.speech.get("plain", {}).get("speech") or "")

    first = mock_openai_client.responses.create.await_args_list[0].kwargs
    assert first.get("previous_response_id") is None
    first_instructions = first.get("instructions") or ""
    now1 = dt_util.now()
    ha_time_1 = (
        f"Current time is {now1.strftime('%H:%M:%S')}. "
        f"Today's date is {now1.strftime('%Y-%m-%d')}."
    )
    # Chat-only / no Assist injects HA DATE_TIME_PROMPT; Assist omits it when
    # GetDateTime is present.
    if not has_assist:
        assert ha_time_1 in first_instructions
    else:
        assert "Current time is " not in first_instructions
    assert VOLATILE_CONTEXT_START in first_instructions
    assert "Current local time:" in first_instructions

    freezer.move_to("2026-12-30 19:02:17")
    now2 = dt_util.now()
    assert now2.minute == 2

    chat_log2 = ChatLog(hass=hass, conversation_id=conv_id)
    chat_log2.async_add_user_content(
        conversation.UserContent(content="What time is it?")
    )
    user_input2 = conversation.ConversationInput(
        text="What time is it?",
        context=Context(),
        conversation_id=conv_id,
        device_id=None,
        satellite_id=None,
        language="en",
        agent_id=entity.entity_id,
    )
    with patch.object(entity, "_llm_options", return_value=opts):
        result2 = await entity._async_handle_message_inner(  # noqa: SLF001
            user_input2, chat_log2
        )
    assert "Second" in (result2.response.speech.get("plain", {}).get("speech") or "")

    second = mock_openai_client.responses.create.await_args_list[-1].kwargs
    assert second.get("previous_response_id") == "resp_e2e1"
    assert second.get("instructions") in (None, "")
    user_items = [
        i for i in second["input"] if isinstance(i, dict) and i.get("role") == "user"
    ]
    assert user_items, second["input"]
    assert user_items[-1].get("content") == "What time is it?"
    sys_items = [
        i for i in second["input"] if isinstance(i, dict) and i.get("role") == "system"
    ]
    assert sys_items, "chained turn must deliver volatile context via input"
    combined = "\n".join(str(i.get("content") or "") for i in sys_items)
    assert now2.strftime("%H:%M") in combined or f"{now2.hour:02d}:{now2.minute:02d}" in combined
    if not has_assist:
        ha_time_2 = (
            f"Current time is {now2.strftime('%H:%M:%S')}. "
            f"Today's date is {now2.strftime('%Y-%m-%d')}."
        )
        assert ha_time_2 in combined


async def test_response_memory_default_remains_off() -> None:
    """Server-side memory stays opt-in (#85 NG-1)."""
    from custom_components.grok_conversation.const import (
        RECOMMENDED_RESPONSE_MEMORY,
    )

    assert RECOMMENDED_RESPONSE_MEMORY is False

