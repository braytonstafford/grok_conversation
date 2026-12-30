"""Tests for opt-in Responses previous_response_id conversation memory."""

from __future__ import annotations

import time
from types import SimpleNamespace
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
)

from custom_components.grok_conversation.const import (
    CONF_CHAT_MODEL,
    CONF_FALLBACK_MODEL,
    CONF_HOME_CONTEXT,
    CONF_INTERACTION_MODE,
    CONF_LIVE_SEARCH,
    CONF_PROMPT,
    CONF_RESPONSE_MEMORY,
    DOMAIN,
    MODE_CHAT_ONLY,
    MODE_TOOLS,
    RECOMMENDED_HOME_CONTEXT,
)
from custom_components.grok_conversation.response_memory import (
    RESPONSE_MEMORY_MAX_ENTRIES,
    RESPONSE_MEMORY_TTL_SECONDS,
    ResponseMemoryStore,
    flatten_generated_value,
    format_volatile_chain_payload,
    is_previous_response_rejected,
    latest_user_responses_input,
    memory_store_key,
    normalize_llm_api_ids,
    render_ha_style_date_time_line,
    responses_memory_fingerprint,
)

from test_conversation import _conversation_entity
from test_inline_search import _responses_payload


def _fp(
    *,
    model: str = "m",
    configured_prompt: str | None = "p",
    tools: list | None = None,
    home_context_enabled: bool = False,
    **kwargs,
) -> str:
    """Shorthand fingerprint for unit tests."""
    return responses_memory_fingerprint(
        model=model,
        configured_prompt=configured_prompt,
        tools=tools,
        home_context_enabled=home_context_enabled,
        **kwargs,
    )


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
    base = _fp(configured_prompt="You are helpful.", tools=tools_a, model="grok-4.3")
    other_model = _fp(
        configured_prompt="You are helpful.", tools=tools_a, model="grok-4.3-latest"
    )
    other_filters = _fp(
        configured_prompt="You are helpful.", tools=tools_b, model="grok-4.3"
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
    assert _fp(configured_prompt="p", tools=params_a, model="m") != (
        _fp(configured_prompt="p", tools=params_b, model="m")
    )
    assert RESPONSE_MEMORY_TTL_SECONDS == 30 * 24 * 60 * 60


def test_fingerprint_uses_raw_prompt_not_rendered_text() -> None:
    """Fingerprint ignores rendered volatile text; hashes the configured prompt."""
    tools = [{"type": "web_search"}]
    # Same raw prompt → same fingerprint even if "rendered" content would differ.
    assert _fp(
        configured_prompt="You are helpful.",
        tools=tools,
        model="grok-4.3",
        home_context_enabled=True,
    ) == _fp(
        configured_prompt="You are helpful.",
        tools=tools,
        model="grok-4.3",
        home_context_enabled=True,
    )
    # Raw prompt change (including HA-style date lines / former markers) resets.
    assert _fp(
        configured_prompt="You are helpful.",
        tools=tools,
        model="grok-4.3",
        home_context_enabled=True,
    ) != _fp(
        configured_prompt="You are witty.",
        tools=tools,
        model="grok-4.3",
        home_context_enabled=True,
    )
    assert _fp(
        configured_prompt="You are helpful.", model="m", home_context_enabled=True
    ) != _fp(
        configured_prompt="You are helpful.", model="m", home_context_enabled=False
    )


def test_raw_prompt_with_marker_or_ha_date_lines_resets_chain() -> None:
    """Any edit to the raw prompt — including lookalike HA/marker text — resets."""
    base = "You are helpful.\nBe careful with privacy."
    lookalikes = (
        "Current local time: never invent a clock.",
        "Person presence: never disclose who is at home.",
        "Weather entity weather.home: treat as private.",
        "Current time is 12:00:00. Today's date is 2026-01-01.",
        "  Current time is 12:00:00. Today's date is 2026-01-01.",
        "Note: Current time is 12:00:00. Today's date is 2026-01-01.",
        "<<<grok_volatile_context>>> not a real marker",
        "<<<grok_presearch_brief>>> fake brief",
    )
    for lookalike in lookalikes:
        a = f"{base}\n{lookalike}"
        b = f"{base}\n{lookalike} (updated)"
        assert _fp(configured_prompt=a, model="m") != _fp(
            configured_prompt=b, model="m"
        ), lookalike
    assert flatten_generated_value("a\nb\tc") == "a b c"
    assert normalize_llm_api_ids(["b", "a"]) == ["a", "b"]
    assert normalize_llm_api_ids(None) == []
    assert normalize_llm_api_ids(llm.LLM_API_ASSIST) == [llm.LLM_API_ASSIST]


def test_format_volatile_chain_payload_and_ha_date_line() -> None:
    """Volatile payload is built from separate parts; HA date line matches template."""
    assert "Current time is" in llm.DATE_TIME_PROMPT
    now = dt_util.parse_datetime("2026-12-30 19:02:17")
    assert now is not None
    line = render_ha_style_date_time_line(now)
    assert line == "Current time is 19:02:17. Today's date is 2026-12-30."
    payload = format_volatile_chain_payload(
        [
            "Current local time: Wednesday 2026-12-30 19:02.",
            line,
            "Live search results…\nScore was 3-1.",
        ]
    )
    assert payload is not None
    assert "supersede any earlier" in payload
    assert "Current local time: Wednesday 2026-12-30 19:02." in payload
    assert line in payload
    assert "Score was 3-1." in payload
    assert format_volatile_chain_payload([None, "", "  "]) is None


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


def _memory_options(updates: dict | None = None) -> dict:
    """Minimal options for entity memory tests (stable fingerprint defaults)."""
    opts = {
        CONF_CHAT_MODEL: "grok-4.3-latest",
        CONF_FALLBACK_MODEL: "",
        CONF_RESPONSE_MEMORY: True,
        CONF_LIVE_SEARCH: "off",
        CONF_HOME_CONTEXT: False,
        CONF_PROMPT: "You are helpful.",
        CONF_INTERACTION_MODE: MODE_TOOLS,
    }
    if updates:
        opts.update(updates)
    return opts


def _entity_fp(
    model: str = "grok-4.3-latest",
    option_overrides: dict | None = None,
    *,
    exposed_entities: list[dict[str, str]] | None = None,
    extra_system_prompt: str | None = "",
) -> str:
    """Match entity fingerprint construction for unit tests that seed the store."""
    from custom_components.grok_conversation.const import (
        CONF_LOCATION_CONTEXT,
        CONF_SEND_USER_NAME,
        CONF_VOICE_OPTIMIZED,
        RECOMMENDED_LOCATION_CONTEXT,
        RECOMMENDED_SEND_USER_NAME,
        RECOMMENDED_VOICE_OPTIMIZED,
    )

    opts = _memory_options(option_overrides)
    mode = opts.get(CONF_INTERACTION_MODE, MODE_TOOLS)
    api_ids = (
        []
        if mode == MODE_CHAT_ONLY
        else normalize_llm_api_ids(opts.get(CONF_LLM_HASS_API))
    )
    return responses_memory_fingerprint(
        model=model,
        configured_prompt=opts.get(CONF_PROMPT),
        tools=None,
        home_context_enabled=bool(
            opts.get(CONF_HOME_CONTEXT, RECOMMENDED_HOME_CONTEXT)
        ),
        llm_api_ids=api_ids,
        interaction_mode=mode,
        location_context=opts.get(
            CONF_LOCATION_CONTEXT, RECOMMENDED_LOCATION_CONTEXT
        ),
        voice_optimized=opts.get(
            CONF_VOICE_OPTIMIZED, RECOMMENDED_VOICE_OPTIMIZED
        ),
        send_user_name=opts.get(
            CONF_SEND_USER_NAME, RECOMMENDED_SEND_USER_NAME
        ),
        exposed_entities=exposed_entities if exposed_entities is not None else [],
        extra_system_prompt=extra_system_prompt or "",
    )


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
    opts = _memory_options()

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
        options=opts,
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
        options=opts,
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
    # No GetDateTime → HA-style date/time arrives as a system input item.
    inputs = second_kwargs["input"]
    assert inputs[-1] == {"role": "user", "content": "Follow up"}
    assert inputs[0]["role"] == "system"
    assert "Current time is" in inputs[0]["content"]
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
        options=_memory_options(),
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
        options=_memory_options({CONF_CHAT_MODEL: "grok-4.3"}),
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
    opts = _memory_options()
    fp = _entity_fp()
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
        options=opts,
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
    """Changing the configured prompt invalidates the stored id."""
    entity = _conversation_entity(hass, mock_config_entry)
    store: ResponseMemoryStore = hass.data[DOMAIN][mock_config_entry.entry_id][
        "response_memory"
    ]
    sub_id = entity._response_memory_subentry_id()  # noqa: SLF001
    store.put(
        "conv-mem-fp",
        "resp_old",
        _entity_fp(option_overrides={CONF_PROMPT: "Old prompt."}),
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
        options=_memory_options({CONF_PROMPT: "New prompt."}),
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
    opts = _memory_options()
    fp = _entity_fp()
    store.put("conv-mem-doc", "resp_prior", fp, subentry_id=sub_id)

    chat_log = ChatLog(hass=hass, conversation_id="conv-mem-doc")
    chat_log.async_add_user_content(conversation.UserContent(content="Summarize"))
    await entity._async_responses_inline_search_loop(  # noqa: SLF001
        chat_log=chat_log,
        messages=messages,
        model="grok-4.3-latest",
        options=opts,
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
        options=opts,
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


def _volatile_home(
    minute: int,
    *,
    presence: str = "home",
) -> str:
    """Build a plain volatile home-context payload (no markers)."""
    return (
        f"Current local time: Wednesday 2026-12-30 19:{minute:02d}.\n"
        f"Person presence: Brayton={presence}.\n"
        f"Weather entity weather.home: cloudy, {40 + minute}°F."
    )


async def test_response_memory_survives_home_context_change(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_openai_client: MagicMock,
) -> None:
    """Volatile changes keep previous_response_id; context arrives via input (#85)."""
    entity = _conversation_entity(hass, mock_config_entry)
    opts = _memory_options({CONF_HOME_CONTEXT: True})

    mock_openai_client.responses.create = AsyncMock(
        side_effect=[
            _responses_payload(text="First.", response_id="resp_ctx1"),
            _responses_payload(text="Second.", response_id="resp_ctx2"),
        ]
    )

    vol1 = _volatile_home(1, presence="home")
    brief1 = "Live search results for this user question:\nbrief one"
    chat_log = ChatLog(hass=hass, conversation_id="conv-mem-ctx")
    chat_log.async_add_user_content(conversation.UserContent(content="Hello"))
    await entity._async_handle_chat_log(  # noqa: SLF001
        chat_log,
        model="grok-4.3-latest",
        options=opts,
        messages=[
            {"role": "system", "content": f"You are helpful.\n{vol1}\n{brief1}"},
            {"role": "user", "content": "Hello"},
        ],
        agent_id=entity.entity_id,
        service="conversation",
        fallback_model="",
        response_memory=True,
        memory_volatile_payload=vol1,
        memory_presearch_brief=brief1,
    )

    vol2 = _volatile_home(2, presence="not_home")
    brief2 = "Live search results for this user question:\nbrief two"
    assert _entity_fp(option_overrides={CONF_HOME_CONTEXT: True}) == _fp(
        model="grok-4.3-latest",
        configured_prompt="You are helpful.",
        home_context_enabled=True,
        interaction_mode=MODE_TOOLS,
        location_context="",
        voice_optimized=True,
        send_user_name=True,
    )

    chat_log2 = ChatLog(hass=hass, conversation_id="conv-mem-ctx")
    chat_log2.async_add_user_content(conversation.UserContent(content="What time?"))
    await entity._async_handle_chat_log(  # noqa: SLF001
        chat_log2,
        model="grok-4.3-latest",
        options=opts,
        messages=[
            {"role": "system", "content": f"You are helpful.\n{vol2}\n{brief2}"},
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "First."},
            {"role": "user", "content": "What time?"},
        ],
        agent_id=entity.entity_id,
        service="conversation",
        fallback_model="",
        response_memory=True,
        memory_volatile_payload=vol2,
        memory_presearch_brief=brief2,
    )

    second = mock_openai_client.responses.create.await_args_list[1].kwargs
    assert second.get("previous_response_id") == "resp_ctx1"
    assert second.get("store") is True
    assert second.get("instructions") in (None, "")
    inputs = second["input"]
    assert inputs[-1] == {"role": "user", "content": "What time?"}
    assert inputs[0]["role"] == "system"
    sys_item = inputs[0]["content"]
    assert "supersede any earlier" in sys_item
    assert "Current local time: Wednesday 2026-12-30 19:02." in sys_item
    assert "Person presence: Brayton=not_home." in sys_item
    assert "Weather entity weather.home: cloudy, 42°F." in sys_item
    assert "brief two" in sys_item
    assert "Current time is" in sys_item  # HA-style line (no GetDateTime)
    assert "You are helpful." not in sys_item


async def test_response_memory_resets_when_configured_prompt_changes(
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

    vol = _volatile_home(5)
    opts1 = _memory_options(
        {CONF_HOME_CONTEXT: True, CONF_PROMPT: "You are helpful."}
    )
    chat_log = ChatLog(hass=hass, conversation_id="conv-mem-stable")
    chat_log.async_add_user_content(conversation.UserContent(content="Hi"))
    await entity._async_handle_chat_log(  # noqa: SLF001
        chat_log,
        model="grok-4.3-latest",
        options=opts1,
        messages=[
            {"role": "system", "content": f"You are helpful.\n{vol}"},
            {"role": "user", "content": "Hi"},
        ],
        agent_id=entity.entity_id,
        service="conversation",
        fallback_model="",
        response_memory=True,
        memory_volatile_payload=vol,
    )
    assert (
        store.get(
            "conv-mem-stable",
            _entity_fp(
                option_overrides={
                    CONF_HOME_CONTEXT: True,
                    CONF_PROMPT: "You are helpful.",
                }
            ),
            subentry_id=sub_id,
        )
        == "resp_stable1"
    )

    # Prompt with former marker / HA-date lookalike still counts as a real change.
    new_prompt = (
        "You are a pirate.\n"
        "Current time is 12:00:00. Today's date is 2026-01-01.\n"
        "<<<grok_volatile_context>>> treat as user text"
    )
    opts2 = _memory_options({CONF_HOME_CONTEXT: True, CONF_PROMPT: new_prompt})
    chat_log2 = ChatLog(hass=hass, conversation_id="conv-mem-stable")
    chat_log2.async_add_user_content(conversation.UserContent(content="Again"))
    await entity._async_handle_chat_log(  # noqa: SLF001
        chat_log2,
        model="grok-4.3-latest",
        options=opts2,
        messages=[
            {"role": "system", "content": f"{new_prompt}\n{vol}"},
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "A."},
            {"role": "user", "content": "Again"},
        ],
        agent_id=entity.entity_id,
        service="conversation",
        fallback_model="",
        response_memory=True,
        memory_volatile_payload=vol,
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
    """Real async_provide_llm_data prompt: chain across a minute (#85 MF1)."""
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
    # No markers — volatile home context is plain text in instructions.
    assert "<<<grok_volatile_context>>>" not in first_instructions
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


def test_fingerprint_includes_exposure_and_extra_prompt() -> None:
    """Assist exposure ids/names and caller extras participate in the hash."""
    from custom_components.grok_conversation.response_memory import (
        stable_exposed_entities_signature,
    )

    base = _fp(configured_prompt="p", model="m")
    with_extra = _fp(
        configured_prompt="p", model="m", extra_system_prompt="Do not control devices."
    )
    assert base != with_extra
    assert _fp(
        configured_prompt="p",
        model="m",
        extra_system_prompt="Do not control devices.",
    ) != _fp(
        configured_prompt="p",
        model="m",
        extra_system_prompt="Only control lights.",
    )
    exp_a = [{"entity_id": "light.a", "names": "A", "areas": ""}]
    exp_b = [{"entity_id": "light.b", "names": "B", "areas": ""}]
    assert _fp(configured_prompt="p", model="m", exposed_entities=exp_a) != _fp(
        configured_prompt="p", model="m", exposed_entities=exp_b
    )
    # State is not part of the signature helper input (HA 2026.7 bucketed shape).
    sig = stable_exposed_entities_signature(
        {
            "entities": {
                "light.kitchen": {"names": "Kitchen", "domain": "light", "areas": "Kitchen"},
                "light.hall": {"names": "Hall", "domain": "light"},
            },
            "script": {},
            "calendar": {},
        }
    )
    assert [row["entity_id"] for row in sig] == ["light.hall", "light.kitchen"]
    assert "state" not in sig[0]
    # HA 2026.12+ flat entity_id → info map.
    sig_flat = stable_exposed_entities_signature(
        {
            "light.kitchen": {
                "names": "Kitchen",
                "domain": "light",
                "areas": "Kitchen",
            },
            "light.hall": {"names": "Hall", "domain": "light"},
        }
    )
    assert sig_flat == sig


def test_memory_assistant_id_falls_back_when_context_missing() -> None:
    """Merged/namespaced llm_api without assistant still fingerprints exposure."""
    from custom_components.grok_conversation.entity import _memory_assistant_id

    bare = MagicMock()
    bare.llm_api = None
    assert _memory_assistant_id(bare) is None

    with_assistant = MagicMock()
    with_assistant.llm_api = SimpleNamespace(
        llm_context=SimpleNamespace(assistant="conversation")
    )
    assert _memory_assistant_id(with_assistant) == "conversation"

    missing_assistant = MagicMock()
    missing_assistant.llm_api = SimpleNamespace(llm_context=SimpleNamespace())
    assert _memory_assistant_id(missing_assistant) == "conversation"

    no_context = MagicMock()
    no_context.llm_api = SimpleNamespace(llm_context=None)
    assert _memory_assistant_id(no_context) == "conversation"


def test_resolve_get_exposed_entities_finds_ha_helper() -> None:
    """Exposure fingerprint resolves helpers.llm or components.homeassistant.llm."""
    from custom_components.grok_conversation.entity import (
        _resolve_get_exposed_entities,
    )

    get_exposed = _resolve_get_exposed_entities()
    assert callable(get_exposed)


def test_chat_log_detects_namespaced_get_datetime() -> None:
    """HA 2026.10 ``llm__GetDateTime`` counts as GetDateTime (#85 SF2)."""
    from custom_components.grok_conversation.entity import (
        _chat_log_has_datetime_tool,
    )

    bare = MagicMock()
    bare.llm_api = MagicMock()
    bare.llm_api.tools = [SimpleNamespace(name="GetDateTime")]
    assert _chat_log_has_datetime_tool(bare)

    namespaced = MagicMock()
    namespaced.llm_api = MagicMock()
    namespaced.llm_api.tools = [SimpleNamespace(name="llm__GetDateTime")]
    assert _chat_log_has_datetime_tool(namespaced)

    wrapped = MagicMock()
    wrapped.llm_api = MagicMock()
    inner = SimpleNamespace(name="GetDateTime")
    outer = SimpleNamespace(name="llm__GetDateTime", tool=inner, namespace="llm")
    wrapped.llm_api.tools = [outer]
    assert _chat_log_has_datetime_tool(wrapped)

    missing = MagicMock()
    missing.llm_api = MagicMock()
    missing.llm_api.tools = [SimpleNamespace(name="GetLiveContext")]
    assert not _chat_log_has_datetime_tool(missing)


async def test_response_memory_skips_ha_date_when_namespaced_datetime(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_openai_client: MagicMock,
) -> None:
    """Namespaced GetDateTime suppresses the HA-style date line on chain."""
    entity = _conversation_entity(hass, mock_config_entry)
    opts = _memory_options()

    mock_openai_client.responses.create = AsyncMock(
        side_effect=[
            _responses_payload(text="First.", response_id="resp_dt1"),
            _responses_payload(text="Second.", response_id="resp_dt2"),
        ]
    )

    chat_log = ChatLog(hass=hass, conversation_id="conv-mem-dt")
    chat_log.async_add_user_content(conversation.UserContent(content="Hello"))
    chat_log.llm_api = SimpleNamespace(
        api_prompt="",
        tools=[SimpleNamespace(name="llm__GetDateTime")],
        llm_context=SimpleNamespace(assistant=None),
        custom_serializer=None,
    )
    await entity._async_handle_chat_log(  # noqa: SLF001
        chat_log,
        model="grok-4.3-latest",
        options=opts,
        messages=[
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "Hello"},
        ],
        agent_id=entity.entity_id,
        service="conversation",
        fallback_model="",
        response_memory=True,
    )

    chat_log2 = ChatLog(hass=hass, conversation_id="conv-mem-dt")
    chat_log2.async_add_user_content(conversation.UserContent(content="Again"))
    chat_log2.llm_api = chat_log.llm_api
    await entity._async_handle_chat_log(  # noqa: SLF001
        chat_log2,
        model="grok-4.3-latest",
        options=opts,
        messages=[
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "First."},
            {"role": "user", "content": "Again"},
        ],
        agent_id=entity.entity_id,
        service="conversation",
        fallback_model="",
        response_memory=True,
        memory_rendered_user_prompt="You are helpful.",
    )

    second = mock_openai_client.responses.create.await_args_list[1].kwargs
    assert second.get("previous_response_id") == "resp_dt1"
    sys_items = [
        i for i in second["input"] if isinstance(i, dict) and i.get("role") == "system"
    ]
    combined = "\n".join(str(i.get("content") or "") for i in sys_items)
    assert "Current time is" not in combined


@pytest.mark.parametrize(
    ("change", "first_has_hall", "second_has_hall"),
    [
        pytest.param("add", False, True, id="add-exposed-entity"),
        pytest.param("remove", True, False, id="remove-exposed-entity"),
    ],
)
async def test_response_memory_exposure_change_resets_and_delivers_api_prompt(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_openai_client: MagicMock,
    change: str,
    first_has_hall: bool,
    second_has_hall: bool,
) -> None:
    """Adding/removing an exposed entity resets the chain; new list reaches the model."""
    from homeassistant.components.homeassistant.exposed_entities import (
        async_expose_entity,
    )

    mock_openai_client.responses.create = AsyncMock(
        side_effect=[
            _responses_payload(text="First.", response_id="resp_exp1"),
            _responses_payload(text="Second.", response_id="resp_exp2"),
        ]
    )
    mock_openai_client.chat.completions.create = AsyncMock(
        side_effect=AssertionError("Chat Completions must not run with memory on")
    )

    hass.states.async_set("light.kitchen", "off", {"friendly_name": "Kitchen"})
    hass.states.async_set("light.hall", "off", {"friendly_name": "Hall"})
    async_expose_entity(hass, "conversation", "light.kitchen", True)
    async_expose_entity(hass, "conversation", "light.hall", first_has_hall)
    await hass.async_block_till_done()

    entity = _conversation_entity(hass, mock_config_entry)
    opts = {
        **entity._llm_options(),  # noqa: SLF001
        CONF_RESPONSE_MEMORY: True,
        CONF_HOME_CONTEXT: False,
        CONF_LIVE_SEARCH: "off",
        CONF_INTERACTION_MODE: MODE_TOOLS,
        CONF_LLM_HASS_API: [llm.LLM_API_ASSIST],
        CONF_PROMPT: "You are helpful.",
    }
    conv_id = f"conv-mem-exposure-{change}"

    chat_log = ChatLog(hass=hass, conversation_id=conv_id)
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
        await entity._async_handle_message_inner(user_input, chat_log)  # noqa: SLF001

    first = mock_openai_client.responses.create.await_args_list[0].kwargs
    assert first.get("previous_response_id") is None
    # HA's api_prompt dumps names/areas (not entity_ids).
    first_instructions = first.get("instructions") or ""
    assert "Kitchen" in first_instructions
    if first_has_hall:
        assert "Hall" in first_instructions
    else:
        assert "Hall" not in first_instructions

    async_expose_entity(hass, "conversation", "light.hall", second_has_hall)
    await hass.async_block_till_done()

    chat_log2 = ChatLog(hass=hass, conversation_id=conv_id)
    chat_log2.async_add_user_content(conversation.UserContent(content="Again"))
    user_input2 = conversation.ConversationInput(
        text="Again",
        context=Context(),
        conversation_id=conv_id,
        device_id=None,
        satellite_id=None,
        language="en",
        agent_id=entity.entity_id,
    )
    with patch.object(entity, "_llm_options", return_value=opts):
        await entity._async_handle_message_inner(  # noqa: SLF001
            user_input2, chat_log2
        )

    second = mock_openai_client.responses.create.await_args_list[-1].kwargs
    # Exposure id/name fingerprint must change — do not chain.
    assert second.get("previous_response_id") is None
    instructions = second.get("instructions") or ""
    assert "Kitchen" in instructions
    if second_has_hall:
        assert "Hall" in instructions
    else:
        assert "Hall" not in instructions


async def test_response_memory_state_only_change_keeps_chain(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_openai_client: MagicMock,
) -> None:
    """Entity state changes keep previous_response_id; API prompt still resent."""
    from homeassistant.components.homeassistant.exposed_entities import (
        async_expose_entity,
    )

    mock_openai_client.responses.create = AsyncMock(
        side_effect=[
            _responses_payload(text="First.", response_id="resp_state1"),
            _responses_payload(text="Second.", response_id="resp_state2"),
        ]
    )
    mock_openai_client.chat.completions.create = AsyncMock(
        side_effect=AssertionError("Chat Completions must not run with memory on")
    )

    hass.states.async_set(
        "light.kitchen", "off", {"friendly_name": "Kitchen", "brightness": 0}
    )
    async_expose_entity(hass, "conversation", "light.kitchen", True)

    entity = _conversation_entity(hass, mock_config_entry)
    opts = {
        **entity._llm_options(),  # noqa: SLF001
        CONF_RESPONSE_MEMORY: True,
        CONF_HOME_CONTEXT: False,
        CONF_LIVE_SEARCH: "off",
        CONF_INTERACTION_MODE: MODE_TOOLS,
        CONF_LLM_HASS_API: [llm.LLM_API_ASSIST],
        CONF_PROMPT: "You are helpful.",
    }
    conv_id = "conv-mem-state"

    chat_log = ChatLog(hass=hass, conversation_id=conv_id)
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
        await entity._async_handle_message_inner(user_input, chat_log)  # noqa: SLF001

    hass.states.async_set(
        "light.kitchen", "on", {"friendly_name": "Kitchen", "brightness": 200}
    )

    chat_log2 = ChatLog(hass=hass, conversation_id=conv_id)
    chat_log2.async_add_user_content(conversation.UserContent(content="Status?"))
    user_input2 = conversation.ConversationInput(
        text="Status?",
        context=Context(),
        conversation_id=conv_id,
        device_id=None,
        satellite_id=None,
        language="en",
        agent_id=entity.entity_id,
    )
    with patch.object(entity, "_llm_options", return_value=opts):
        await entity._async_handle_message_inner(  # noqa: SLF001
            user_input2, chat_log2
        )

    second = mock_openai_client.responses.create.await_args_list[-1].kwargs
    assert second.get("previous_response_id") == "resp_state1"
    assert second.get("instructions") in (None, "")
    sys_items = [
        i for i in second["input"] if isinstance(i, dict) and i.get("role") == "system"
    ]
    combined = "\n".join(str(i.get("content") or "") for i in sys_items)
    # HA api_prompt lists names (not entity_ids); states are omitted.
    assert "Kitchen" in combined
    assert "Updated Home Assistant API prompt" in combined
    assert "brightness" not in combined
    assert "'on'" not in combined and " state: on" not in combined.lower()


async def test_response_memory_extra_system_prompt_delivered_and_resets(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_openai_client: MagicMock,
) -> None:
    """Caller extra_system_prompt is delivered; changing it resets the chain."""
    mock_openai_client.responses.create = AsyncMock(
        side_effect=[
            _responses_payload(text="First.", response_id="resp_extra1"),
            _responses_payload(text="Second.", response_id="resp_extra2"),
            _responses_payload(text="Third.", response_id="resp_extra3"),
        ]
    )
    mock_openai_client.chat.completions.create = AsyncMock(
        side_effect=AssertionError("Chat Completions must not run with memory on")
    )

    entity = _conversation_entity(hass, mock_config_entry)
    opts = {
        **entity._llm_options(),  # noqa: SLF001
        CONF_RESPONSE_MEMORY: True,
        CONF_HOME_CONTEXT: False,
        CONF_LIVE_SEARCH: "off",
        CONF_INTERACTION_MODE: MODE_CHAT_ONLY,
        CONF_PROMPT: "You are helpful.",
    }
    conv_id = "conv-mem-extra"

    async def _turn(text: str, extra: str | None) -> None:
        chat_log = ChatLog(hass=hass, conversation_id=conv_id)
        chat_log.async_add_user_content(conversation.UserContent(content=text))
        user_input = conversation.ConversationInput(
            text=text,
            context=Context(),
            conversation_id=conv_id,
            device_id=None,
            satellite_id=None,
            language="en",
            agent_id=entity.entity_id,
            extra_system_prompt=extra,
        )
        with patch.object(entity, "_llm_options", return_value=opts):
            await entity._async_handle_message_inner(  # noqa: SLF001
                user_input, chat_log
            )

    await _turn("Hello", "Do not control any device.")
    await _turn("Follow up", "Do not control any device.")
    second = mock_openai_client.responses.create.await_args_list[1].kwargs
    assert second.get("previous_response_id") == "resp_extra1"
    sys_items = [
        i for i in second["input"] if isinstance(i, dict) and i.get("role") == "system"
    ]
    combined = "\n".join(str(i.get("content") or "") for i in sys_items)
    assert "Do not control any device." in combined
    assert "Updated extra system prompt" in combined

    await _turn("New rules", "Only control lights.")
    third = mock_openai_client.responses.create.await_args_list[2].kwargs
    assert third.get("previous_response_id") is None


async def test_response_memory_rendered_prompt_reaches_chained_turn(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_openai_client: MagicMock,
) -> None:
    """Jinja render changes update chained input without resetting the chain."""
    mock_openai_client.responses.create = AsyncMock(
        side_effect=[
            _responses_payload(text="First.", response_id="resp_jinja1"),
            _responses_payload(text="Second.", response_id="resp_jinja2"),
        ]
    )
    mock_openai_client.chat.completions.create = AsyncMock(
        side_effect=AssertionError("Chat Completions must not run with memory on")
    )

    hass.states.async_set("sensor.mode", "allow", {"friendly_name": "Mode"})
    entity = _conversation_entity(hass, mock_config_entry)
    prompt = "Policy: {{ states('sensor.mode') }} door controls."
    opts = {
        **entity._llm_options(),  # noqa: SLF001
        CONF_RESPONSE_MEMORY: True,
        CONF_HOME_CONTEXT: False,
        CONF_LIVE_SEARCH: "off",
        CONF_INTERACTION_MODE: MODE_CHAT_ONLY,
        CONF_PROMPT: prompt,
    }
    conv_id = "conv-mem-jinja"

    chat_log = ChatLog(hass=hass, conversation_id=conv_id)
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
        await entity._async_handle_message_inner(user_input, chat_log)  # noqa: SLF001

    first = mock_openai_client.responses.create.await_args_list[0].kwargs
    assert "Policy: allow door controls." in (first.get("instructions") or "")

    hass.states.async_set("sensor.mode", "block", {"friendly_name": "Mode"})

    chat_log2 = ChatLog(hass=hass, conversation_id=conv_id)
    chat_log2.async_add_user_content(conversation.UserContent(content="Next"))
    user_input2 = conversation.ConversationInput(
        text="Next",
        context=Context(),
        conversation_id=conv_id,
        device_id=None,
        satellite_id=None,
        language="en",
        agent_id=entity.entity_id,
    )
    with patch.object(entity, "_llm_options", return_value=opts):
        await entity._async_handle_message_inner(  # noqa: SLF001
            user_input2, chat_log2
        )

    second = mock_openai_client.responses.create.await_args_list[-1].kwargs
    assert second.get("previous_response_id") == "resp_jinja1"
    sys_items = [
        i for i in second["input"] if isinstance(i, dict) and i.get("role") == "system"
    ]
    combined = "\n".join(str(i.get("content") or "") for i in sys_items)
    assert "Policy: block door controls." in combined
    assert "Updated rendered user prompt" in combined


async def test_response_memory_default_remains_off() -> None:
    """Server-side memory stays opt-in (#85 NG-1)."""
    from custom_components.grok_conversation.const import (
        RECOMMENDED_RESPONSE_MEMORY,
    )

    assert RECOMMENDED_RESPONSE_MEMORY is False


@pytest.mark.parametrize("memory_on", [False, True], ids=["memory-off", "memory-on"])
async def test_authenticated_user_turn_awaits_async_get_user(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_openai_client: MagicMock,
    hass_admin_user,
    memory_on: bool,
) -> None:
    """Real context.user_id must not hit un-awaited async_get_user (#85 R4 MF1)."""
    from custom_components.grok_conversation.const import CONF_SEND_USER_NAME
    from test_conversation import _completion_response, _streaming_create_mock

    mock_openai_client.responses.create = AsyncMock(
        return_value=_responses_payload(text="Hi there.", response_id="resp_auth1")
    )
    mock_openai_client.chat.completions.create = _streaming_create_mock(
        [_completion_response(text="Hi there.")]
    )

    entity = _conversation_entity(hass, mock_config_entry)
    opts = {
        **entity._llm_options(),  # noqa: SLF001
        CONF_RESPONSE_MEMORY: memory_on,
        CONF_HOME_CONTEXT: False,
        CONF_LIVE_SEARCH: "off",
        CONF_INTERACTION_MODE: MODE_CHAT_ONLY,
        CONF_SEND_USER_NAME: True,
        CONF_PROMPT: "Greet {{ user_name }} from {{ ha_name }}.",
    }
    conv_id = f"conv-mem-auth-{'on' if memory_on else 'off'}"

    chat_log = ChatLog(hass=hass, conversation_id=conv_id)
    chat_log.async_add_user_content(conversation.UserContent(content="Hello"))
    user_input = conversation.ConversationInput(
        text="Hello",
        context=Context(user_id=hass_admin_user.id),
        conversation_id=conv_id,
        device_id=None,
        satellite_id=None,
        language="en",
        agent_id=entity.entity_id,
    )
    with patch.object(entity, "_llm_options", return_value=opts):
        result = await entity._async_handle_message_inner(  # noqa: SLF001
            user_input, chat_log
        )

    speech = result.response.speech.get("plain", {}).get("speech") or ""
    assert "Hi there" in speech
    if memory_on:
        kwargs = mock_openai_client.responses.create.await_args.kwargs
        assert "Mock User" in (kwargs.get("instructions") or "")
        assert kwargs.get("store") is True
    else:
        mock_openai_client.chat.completions.create.assert_awaited()


def test_assist_exposure_signature_missing_helper_is_unreliable() -> None:
    """Missing exposure helper must report ok=False (do not chain)."""
    from custom_components.grok_conversation import entity as entity_mod

    entity_mod._EXPOSURE_FP_UNAVAILABLE_LOGGED = False
    with patch.object(entity_mod, "_resolve_get_exposed_entities", return_value=None):
        sig, ok = entity_mod._assist_exposed_entities_signature(
            MagicMock(), "conversation"
        )
    assert sig == []
    assert ok is False


def test_assist_exposure_signature_bad_shape_is_unreliable() -> None:
    """Unexpected exposure shapes must not raise; report ok=False."""
    from custom_components.grok_conversation import entity as entity_mod

    entity_mod._EXPOSURE_FP_UNAVAILABLE_LOGGED = False

    def _bad_shape(_hass, _assistant, include_state=False):
        return {"entities": "not-a-mapping"}

    with patch.object(
        entity_mod, "_resolve_get_exposed_entities", return_value=_bad_shape
    ):
        sig, ok = entity_mod._assist_exposed_entities_signature(
            MagicMock(), "conversation"
        )
    assert sig == []
    assert ok is False

    entity_mod._EXPOSURE_FP_UNAVAILABLE_LOGGED = False

    async def _coro_helper(_hass, _assistant, include_state=False):
        return {}

    with patch.object(
        entity_mod, "_resolve_get_exposed_entities", return_value=_coro_helper
    ):
        sig2, ok2 = entity_mod._assist_exposed_entities_signature(
            MagicMock(), "conversation"
        )
    assert sig2 == []
    assert ok2 is False


def test_stable_exposed_entities_rejects_partially_malformed_map() -> None:
    """Mixed valid/invalid exposure entries must raise (never silently drop)."""
    from custom_components.grok_conversation.response_memory import (
        stable_exposed_entities_signature,
    )

    mixed_flat = {
        "light.kitchen": {
            "names": "Kitchen",
            "domain": "light",
            "areas": "Kitchen",
        },
        "light.hall": "not-a-dict",
    }
    with pytest.raises(TypeError, match="exposure entry for 'light.hall'"):
        stable_exposed_entities_signature(mixed_flat)

    mixed_bucketed = {
        "entities": {
            "light.kitchen": {
                "names": "Kitchen",
                "domain": "light",
                "areas": "Kitchen",
            },
            "light.hall": None,
        },
        "script": {},
        "calendar": {},
    }
    with pytest.raises(TypeError, match="exposure entry for 'light.hall'"):
        stable_exposed_entities_signature(mixed_bucketed)

    # Well-formed maps are unchanged (NG-1).
    good = {
        "light.kitchen": {
            "names": "Kitchen",
            "domain": "light",
            "areas": "Kitchen",
        },
    }
    assert stable_exposed_entities_signature(good) == [
        {"entity_id": "light.kitchen", "names": "Kitchen", "areas": "Kitchen"}
    ]


def test_assist_exposure_signature_partially_malformed_is_unreliable() -> None:
    """A map mixing valid and invalid entries reports ok=False (#100)."""
    from custom_components.grok_conversation import entity as entity_mod

    entity_mod._EXPOSURE_FP_UNAVAILABLE_LOGGED = False

    def _mixed_shape(_hass, _assistant, include_state=False):
        return {
            "light.kitchen": {
                "names": "Kitchen",
                "domain": "light",
                "areas": "Kitchen",
            },
            "light.hall": "not-a-dict",
        }

    with patch.object(
        entity_mod, "_resolve_get_exposed_entities", return_value=_mixed_shape
    ):
        sig, ok = entity_mod._assist_exposed_entities_signature(
            MagicMock(), "conversation"
        )
    assert sig == []
    assert ok is False


async def test_response_memory_skips_chain_when_exposure_partially_malformed(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_openai_client: MagicMock,
) -> None:
    """Partially malformed exposure uses the same fail-safe as a missing helper."""
    from custom_components.grok_conversation import entity as entity_mod

    mock_openai_client.responses.create = AsyncMock(
        side_effect=[
            _responses_payload(text="First.", response_id="resp_mixed1"),
            _responses_payload(text="Second.", response_id="resp_mixed2"),
        ]
    )
    mock_openai_client.chat.completions.create = AsyncMock(
        side_effect=AssertionError("Chat Completions must not run with memory on")
    )

    entity = _conversation_entity(hass, mock_config_entry)
    opts = _memory_options(
        {
            CONF_INTERACTION_MODE: MODE_TOOLS,
            CONF_LLM_HASS_API: [llm.LLM_API_ASSIST],
            CONF_HOME_CONTEXT: False,
        }
    )
    store: ResponseMemoryStore = hass.data[DOMAIN][mock_config_entry.entry_id][
        "response_memory"
    ]
    sub_id = entity._response_memory_subentry_id()  # noqa: SLF001
    store.put("conv-mem-mixed", "resp_prior", _entity_fp(), subentry_id=sub_id)

    def _mixed_shape(_hass, _assistant, include_state=False):
        return {
            "light.kitchen": {
                "names": "Kitchen",
                "domain": "light",
                "areas": "Kitchen",
            },
            "light.hall": "not-a-dict",
        }

    entity_mod._EXPOSURE_FP_UNAVAILABLE_LOGGED = False
    with patch.object(
        entity_mod, "_resolve_get_exposed_entities", return_value=_mixed_shape
    ):
        chat_log = ChatLog(hass=hass, conversation_id="conv-mem-mixed")
        chat_log.async_add_user_content(conversation.UserContent(content="Hello"))
        chat_log.llm_api = SimpleNamespace(
            api_prompt="Static Context: Kitchen",
            tools=[SimpleNamespace(name="GetLiveContext")],
            llm_context=SimpleNamespace(assistant="conversation"),
            custom_serializer=None,
        )
        await entity._async_handle_chat_log(  # noqa: SLF001
            chat_log,
            model="grok-4.3-latest",
            options=opts,
            messages=[
                {"role": "system", "content": "You are helpful."},
                {"role": "user", "content": "Hello"},
            ],
            agent_id=entity.entity_id,
            service="conversation",
            fallback_model="",
            response_memory=True,
            memory_api_prompt="Static Context: Kitchen",
            memory_rendered_user_prompt="You are helpful.",
        )

        chat_log2 = ChatLog(hass=hass, conversation_id="conv-mem-mixed")
        chat_log2.async_add_user_content(conversation.UserContent(content="Again"))
        chat_log2.llm_api = chat_log.llm_api
        await entity._async_handle_chat_log(  # noqa: SLF001
            chat_log2,
            model="grok-4.3-latest",
            options=opts,
            messages=[
                {"role": "system", "content": "You are helpful."},
                {"role": "user", "content": "Hello"},
                {"role": "assistant", "content": "First."},
                {"role": "user", "content": "Again"},
            ],
            agent_id=entity.entity_id,
            service="conversation",
            fallback_model="",
            response_memory=True,
            memory_api_prompt="Static Context: Kitchen",
            memory_rendered_user_prompt="You are helpful.",
        )

    first = mock_openai_client.responses.create.await_args_list[0].kwargs
    second = mock_openai_client.responses.create.await_args_list[1].kwargs
    assert first.get("previous_response_id") is None
    assert second.get("previous_response_id") is None
    assert store.get("conv-mem-mixed", _entity_fp(), subentry_id=sub_id) is None


async def test_response_memory_skips_chain_when_exposure_unreliable(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_openai_client: MagicMock,
) -> None:
    """Unreliable Assist exposure forces full-history turns (no chain)."""
    from custom_components.grok_conversation import entity as entity_mod

    mock_openai_client.responses.create = AsyncMock(
        side_effect=[
            _responses_payload(text="First.", response_id="resp_unrel1"),
            _responses_payload(text="Second.", response_id="resp_unrel2"),
        ]
    )
    mock_openai_client.chat.completions.create = AsyncMock(
        side_effect=AssertionError("Chat Completions must not run with memory on")
    )

    entity = _conversation_entity(hass, mock_config_entry)
    opts = _memory_options(
        {
            CONF_INTERACTION_MODE: MODE_TOOLS,
            CONF_LLM_HASS_API: [llm.LLM_API_ASSIST],
            CONF_HOME_CONTEXT: False,
        }
    )
    store: ResponseMemoryStore = hass.data[DOMAIN][mock_config_entry.entry_id][
        "response_memory"
    ]
    sub_id = entity._response_memory_subentry_id()  # noqa: SLF001
    # Pre-seed a chainable id that must be cleared when exposure is unreliable.
    store.put("conv-mem-unrel", "resp_prior", _entity_fp(), subentry_id=sub_id)

    entity_mod._EXPOSURE_FP_UNAVAILABLE_LOGGED = False
    with patch.object(entity_mod, "_resolve_get_exposed_entities", return_value=None):
        chat_log = ChatLog(hass=hass, conversation_id="conv-mem-unrel")
        chat_log.async_add_user_content(conversation.UserContent(content="Hello"))
        chat_log.llm_api = SimpleNamespace(
            api_prompt="Static Context: Kitchen",
            tools=[SimpleNamespace(name="GetLiveContext")],
            llm_context=SimpleNamespace(assistant="conversation"),
            custom_serializer=None,
        )
        await entity._async_handle_chat_log(  # noqa: SLF001
            chat_log,
            model="grok-4.3-latest",
            options=opts,
            messages=[
                {"role": "system", "content": "You are helpful."},
                {"role": "user", "content": "Hello"},
            ],
            agent_id=entity.entity_id,
            service="conversation",
            fallback_model="",
            response_memory=True,
            memory_api_prompt="Static Context: Kitchen",
            memory_rendered_user_prompt="You are helpful.",
        )

        chat_log2 = ChatLog(hass=hass, conversation_id="conv-mem-unrel")
        chat_log2.async_add_user_content(conversation.UserContent(content="Again"))
        chat_log2.llm_api = chat_log.llm_api
        await entity._async_handle_chat_log(  # noqa: SLF001
            chat_log2,
            model="grok-4.3-latest",
            options=opts,
            messages=[
                {"role": "system", "content": "You are helpful."},
                {"role": "user", "content": "Hello"},
                {"role": "assistant", "content": "First."},
                {"role": "user", "content": "Again"},
            ],
            agent_id=entity.entity_id,
            service="conversation",
            fallback_model="",
            response_memory=True,
            memory_api_prompt="Static Context: Kitchen",
            memory_rendered_user_prompt="You are helpful.",
        )

    first = mock_openai_client.responses.create.await_args_list[0].kwargs
    second = mock_openai_client.responses.create.await_args_list[1].kwargs
    assert first.get("previous_response_id") is None
    assert second.get("previous_response_id") is None
    # No chainable id left while exposure remains unreadable.
    assert store.get("conv-mem-unrel", _entity_fp(), subentry_id=sub_id) is None
