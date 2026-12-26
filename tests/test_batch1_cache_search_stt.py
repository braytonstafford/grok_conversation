"""Tests for 1.12.0 batch 1: prompt cache, search filters, STT options, image recs."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from aiohttp import FormData
from homeassistant.exceptions import HomeAssistantError

from custom_components.grok_conversation import require_edit_capable_model
from homeassistant.core import HomeAssistant
from homeassistant.data_entry_flow import FlowResultType
from pytest_homeassistant_custom_component.common import MockConfigEntry

from custom_components.grok_conversation.api_helpers import (
    apply_prompt_cache_key,
    async_chat_completion,
    async_responses_completion,
    build_live_search_tools,
    extract_cached_tokens,
    extract_usage,
    normalize_search_date,
    normalize_search_domain,
    normalize_x_handle,
    parse_csv_list,
    search_filters_from_options,
)
from custom_components.grok_conversation.config_flow import RECOMMENDED_OPTIONS
from custom_components.grok_conversation.const import (
    CONF_CHAT_MODEL,
    CONF_LIVE_SEARCH,
    CONF_RECOMMENDED,
    CONF_SEARCH_ALLOWED_DOMAINS,
    CONF_SEARCH_ALLOWED_X_HANDLES,
    CONF_SEARCH_EXCLUDED_DOMAINS,
    CONF_SEARCH_EXCLUDED_X_HANDLES,
    CONF_SEARCH_FROM_DATE,
    CONF_SEARCH_TO_DATE,
    DOMAIN,
    RECOMMENDED_CHAT_MODEL,
)
from custom_components.grok_conversation.stt import parse_vad_threshold
from custom_components.grok_conversation.usage import UsageSnapshot, UsageTracker
from custom_components.grok_conversation.voice_api import (
    _normalize_stt_keyterms,
    async_stt,
)
from custom_components.grok_conversation.voice_const import CONF_STT_VAD_THRESHOLD


# ---------------------------------------------------------------------------
# (a) Image model recommendation messaging
# ---------------------------------------------------------------------------


def test_require_edit_capable_recommends_imagine_2_0() -> None:
    """Error text recommends grok-imagine-image-2.0 (quality retired)."""
    with pytest.raises(HomeAssistantError, match="grok-imagine-image-2.0"):
        require_edit_capable_model("grok-imagine-image")
    # Retired quality slug still accepted as edit-capable (redirects).
    require_edit_capable_model("grok-imagine-image-quality")
    require_edit_capable_model("grok-imagine-image-2.0")


# ---------------------------------------------------------------------------
# (b) Prompt caching + cached token usage
# ---------------------------------------------------------------------------


def test_apply_prompt_cache_key_sets_extra_body() -> None:
    """prompt_cache_key is attached via extra_body without clobbering others."""
    args: dict = {"extra_body": {"foo": 1}}
    apply_prompt_cache_key(args, "conv-abc")
    assert args["extra_body"] == {"foo": 1, "prompt_cache_key": "conv-abc"}
    apply_prompt_cache_key(args, "  ")
    assert args["extra_body"]["prompt_cache_key"] == "conv-abc"
    apply_prompt_cache_key({}, None)
    empty: dict = {}
    apply_prompt_cache_key(empty, None)
    assert "extra_body" not in empty


def test_extract_cached_tokens_chat_and_responses() -> None:
    """Cached tokens come from prompt_tokens_details or input_tokens_details."""
    chat = MagicMock()
    chat.usage = MagicMock(
        prompt_tokens=100,
        completion_tokens=10,
        prompt_tokens_details=MagicMock(cached_tokens=40),
        input_tokens_details=None,
    )
    assert extract_cached_tokens(chat) == 40
    assert extract_usage(chat) == (100, 10, 40)

    resp = MagicMock()
    resp.usage = MagicMock(
        prompt_tokens=None,
        completion_tokens=None,
        input_tokens=80,
        output_tokens=5,
        input_tokens_details=MagicMock(cached_tokens=55),
        prompt_tokens_details=None,
    )
    assert extract_usage(resp) == (80, 5, 55)

    bare = MagicMock()
    bare.usage = None
    assert extract_usage(bare) == (0, 0, 0)


@pytest.mark.asyncio
async def test_chat_completion_sends_prompt_cache_key() -> None:
    """Chat Completions send prompt_cache_key (from explicit arg or user)."""
    client = MagicMock()
    client.chat.completions.create = AsyncMock(return_value=MagicMock())

    await async_chat_completion(
        client,
        model="grok-4.3",
        messages=[{"role": "user", "content": "hi"}],
        prompt_cache_key="ha-conv-1",
    )
    kwargs = client.chat.completions.create.await_args.kwargs
    assert kwargs["extra_body"]["prompt_cache_key"] == "ha-conv-1"

    client.chat.completions.create.reset_mock()
    await async_chat_completion(
        client,
        model="grok-4.3",
        messages=[{"role": "user", "content": "hi"}],
        user="ha-conv-2",
    )
    kwargs = client.chat.completions.create.await_args.kwargs
    assert kwargs["extra_body"]["prompt_cache_key"] == "ha-conv-2"
    assert kwargs["user"] == "ha-conv-2"


@pytest.mark.asyncio
async def test_responses_completion_sends_prompt_cache_key() -> None:
    """Responses API also attaches prompt_cache_key and returns cached count."""
    client = MagicMock()
    response = MagicMock()
    response.output_text = "ok"
    response.citations = None
    response.output = []
    response.usage = MagicMock(
        input_tokens=20,
        output_tokens=3,
        prompt_tokens=None,
        completion_tokens=None,
        input_tokens_details=MagicMock(cached_tokens=12),
        prompt_tokens_details=None,
    )
    client.responses.create = AsyncMock(return_value=response)

    text, p_tok, c_tok, cached = await async_responses_completion(
        client,
        model="grok-4.3",
        messages=[{"role": "user", "content": "news?"}],
        live_search="off",
        prompt_cache_key="ha-conv-3",
    )
    assert text == "ok"
    assert (p_tok, c_tok, cached) == (20, 3, 12)
    kwargs = client.responses.create.await_args.kwargs
    assert kwargs["extra_body"]["prompt_cache_key"] == "ha-conv-3"


@pytest.mark.asyncio
async def test_usage_tracker_records_cached_tokens(hass) -> None:
    """UsageSnapshot and sensors track cached_tokens separately."""
    tracker = UsageTracker(hass, "entry-test")
    tracker.snapshot = UsageSnapshot()
    with patch.object(tracker, "async_save", AsyncMock()):
        await tracker.async_record(
            model="grok-4.3",
            prompt_tokens=100,
            completion_tokens=20,
            cached_tokens=40,
            service="conversation",
        )
    assert tracker.snapshot.cached_tokens == 40
    assert tracker.snapshot.prompt_tokens == 100
    assert tracker.snapshot.by_model["grok-4.3"]["cached_tokens"] == 40
    assert tracker.snapshot.by_service["conversation"]["cached_tokens"] == 40
    data = tracker.snapshot.to_dict()
    assert data["cached_tokens"] == 40
    restored = UsageSnapshot.from_dict(data)
    assert restored.cached_tokens == 40
    # Legacy storage without the field stays at 0
    assert UsageSnapshot.from_dict({"prompt_tokens": 1}).cached_tokens == 0


# ---------------------------------------------------------------------------
# (c) Live Search filters
# ---------------------------------------------------------------------------


def test_parse_csv_list_and_dates() -> None:
    """CSV parsing caps items; dates require a real calendar day."""
    assert parse_csv_list("a.com, b.com\nc.com", max_items=2) == ["a.com", "b.com"]
    assert parse_csv_list(["x", "", "x", "y"], max_items=5) == ["x", "y"]
    assert normalize_search_date("2026-09-28") == "2026-09-28"
    assert normalize_search_date("") is None
    assert normalize_search_date("09/28/2026") is None
    assert normalize_search_date("2026-02-30") is None
    assert normalize_search_date("2026-13-45") is None


def test_normalize_domains_and_handles() -> None:
    """Domains strip scheme/www/path/port; handles strip @; junk is dropped."""
    assert normalize_search_domain("https://www.Example.com/path?q=1") == "example.com"
    assert normalize_search_domain("docs.x.ai:443") == "docs.x.ai"
    assert normalize_search_domain("*.foo.com") is None
    assert normalize_search_domain("not a domain") is None
    assert normalize_search_domain("localhost") is None
    assert normalize_x_handle("@SpaceX") == "SpaceX"
    assert normalize_x_handle("https://x.com/elonmusk") == "elonmusk"
    assert normalize_x_handle("bad handle!") is None
    assert parse_csv_list(
        "https://www.a.com/x, *.bad.com, b.com",
        max_items=5,
        kind="domain",
    ) == ["a.com", "b.com"]
    assert parse_csv_list(
        "@SpaceX, bad!, tesla",
        max_items=20,
        kind="x_handle",
    ) == ["SpaceX", "tesla"]


def test_search_filters_drop_reversed_date_range() -> None:
    """from_date after to_date is ignored at request-build time."""
    filters = search_filters_from_options(
        {
            CONF_SEARCH_FROM_DATE: "2026-10-01",
            CONF_SEARCH_TO_DATE: "2026-09-01",
        }
    )
    assert filters["from_date"] is None
    assert filters["to_date"] is None


def test_build_live_search_tools_web_filters() -> None:
    """Web search uses filters.allowed_domains / excluded_domains."""
    tools = build_live_search_tools(
        "web",
        allowed_domains=["docs.x.ai", "example.com"],
        excluded_domains=["spam.com"],  # ignored when allowed set
    )
    assert tools == [
        {
            "type": "web_search",
            "filters": {"allowed_domains": ["docs.x.ai", "example.com"]},
        }
    ]
    tools = build_live_search_tools(
        "web",
        excluded_domains=["spam.com"],
    )
    assert tools == [
        {"type": "web_search", "filters": {"excluded_domains": ["spam.com"]}}
    ]
    assert build_live_search_tools("web") == [{"type": "web_search"}]


def test_build_live_search_tools_x_filters() -> None:
    """X search attaches handles and date range at the tool root."""
    tools = build_live_search_tools(
        "x",
        allowed_x_handles=["SpaceX"],
        excluded_x_handles=["spam"],  # ignored when allowed set
        from_date="2026-09-28",
        to_date="2026-10-01",
    )
    assert tools == [
        {
            "type": "x_search",
            "allowed_x_handles": ["SpaceX"],
            "from_date": "2026-09-28",
            "to_date": "2026-10-01",
        }
    ]
    tools = build_live_search_tools(
        "full",
        excluded_x_handles=["bot"],
    )
    assert tools[0] == {"type": "web_search"}
    assert tools[1] == {"type": "x_search", "excluded_x_handles": ["bot"]}


def test_search_filters_from_options() -> None:
    """Options → kwargs used by async_responses_completion."""
    filters = search_filters_from_options(
        {
            CONF_SEARCH_ALLOWED_DOMAINS: "a.com, b.com",
            CONF_SEARCH_EXCLUDED_DOMAINS: "c.com",
            CONF_SEARCH_ALLOWED_X_HANDLES: "@elonmusk",
            CONF_SEARCH_EXCLUDED_X_HANDLES: "",
            CONF_SEARCH_FROM_DATE: "2026-01-01",
            CONF_SEARCH_TO_DATE: "bad-date",
        }
    )
    assert filters["allowed_domains"] == ["a.com", "b.com"]
    assert filters["excluded_domains"] == ["c.com"]
    assert filters["allowed_x_handles"] == ["elonmusk"]
    assert filters["excluded_x_handles"] == []
    assert filters["from_date"] == "2026-01-01"
    assert filters["to_date"] is None


def test_search_filters_from_empty_options() -> None:
    """Legacy entries without new keys keep unrestricted search tools."""
    filters = search_filters_from_options({})
    assert filters == {
        "allowed_domains": [],
        "excluded_domains": [],
        "allowed_x_handles": [],
        "excluded_x_handles": [],
        "from_date": None,
        "to_date": None,
    }
    assert build_live_search_tools("full", **filters) == [
        {"type": "web_search"},
        {"type": "x_search"},
    ]


@pytest.mark.asyncio
async def test_responses_completion_passes_search_filters() -> None:
    """Filters land on the Responses tools payload."""
    client = MagicMock()
    response = MagicMock()
    response.output_text = "ok"
    response.citations = None
    response.output = []
    response.usage = MagicMock(
        input_tokens=1,
        output_tokens=1,
        prompt_tokens=None,
        completion_tokens=None,
    )
    client.responses.create = AsyncMock(return_value=response)

    await async_responses_completion(
        client,
        model="grok-4.3",
        messages=[{"role": "user", "content": "news"}],
        live_search="full",
        allowed_domains=["docs.x.ai"],
        allowed_x_handles=["SpaceX"],
        from_date="2026-09-01",
        to_date="2026-10-01",
    )
    tools = client.responses.create.await_args.kwargs["tools"]
    assert tools[0] == {
        "type": "web_search",
        "filters": {"allowed_domains": ["docs.x.ai"]},
    }
    assert tools[1] == {
        "type": "x_search",
        "allowed_x_handles": ["SpaceX"],
        "from_date": "2026-09-01",
        "to_date": "2026-10-01",
    }


# ---------------------------------------------------------------------------
# (d) STT options
# ---------------------------------------------------------------------------


def test_normalize_stt_keyterms() -> None:
    """Keyterms are clipped and capped."""
    assert _normalize_stt_keyterms("Home Assistant, Grok") == [
        "Home Assistant",
        "Grok",
    ]
    assert _normalize_stt_keyterms(["a", "a", "b"]) == ["a", "b"]
    long = "x" * 80
    assert _normalize_stt_keyterms(long) == ["x" * 50]
    assert _normalize_stt_keyterms("") == []
    assert _normalize_stt_keyterms(None) == []


def _stt_session_mock() -> MagicMock:
    session = MagicMock()
    resp = MagicMock()
    resp.status = 200
    resp.json = AsyncMock(return_value={"text": "hello"})
    resp.__aenter__ = AsyncMock(return_value=resp)
    resp.__aexit__ = AsyncMock(return_value=None)
    session.post = MagicMock(return_value=resp)
    return session


def _form_field_names(form: FormData) -> list[str]:
    """Extract multipart field names from aiohttp FormData._fields."""
    names: list[str] = []
    for item in form._fields:
        # aiohttp: (MultiDict(name=...), headers, value)
        head = item[0]
        if isinstance(head, str):
            names.append(head)
        elif hasattr(head, "get"):
            name = head.get("name")
            if name:
                names.append(str(name))
    return names


@pytest.mark.asyncio
async def test_async_stt_sends_optional_fields() -> None:
    """keyterm / filler_words / vad_threshold are form fields before file."""
    session = _stt_session_mock()
    text = await async_stt(
        session,
        "key",
        audio=b"\x00\x01" * 8,
        language="en",
        is_raw_pcm=False,
        keyterms="Assist, Grok",
        filler_words=True,
        vad_threshold=0.4,
    )
    assert text == "hello"
    form: FormData = session.post.call_args.kwargs["data"]
    field_names = _form_field_names(form)
    assert field_names.count("keyterm") == 2
    assert "filler_words" in field_names
    assert "vad_threshold" in field_names
    assert field_names[-1] == "file"  # file must be last


@pytest.mark.asyncio
async def test_async_stt_omits_defaults() -> None:
    """Unset / default STT options leave the form without optional fields."""
    session = _stt_session_mock()
    await async_stt(
        session,
        "key",
        audio=b"\x00\x01" * 8,
        language="en",
        is_raw_pcm=False,
        filler_words=False,
        vad_threshold=0,
    )
    form: FormData = session.post.call_args.kwargs["data"]
    field_names = _form_field_names(form)
    assert "keyterm" not in field_names
    assert "filler_words" not in field_names
    assert "vad_threshold" not in field_names


@pytest.mark.asyncio
@pytest.mark.parametrize("bad_vad", ["not-a-number", -0.5, 1.5, "2"])
async def test_async_stt_omits_bad_vad_threshold(bad_vad) -> None:
    """Non-numeric / out-of-range vad_threshold is treated as unset."""
    session = _stt_session_mock()
    await async_stt(
        session,
        "key",
        audio=b"\x00\x01" * 8,
        language="en",
        is_raw_pcm=False,
        vad_threshold=bad_vad,
    )
    form: FormData = session.post.call_args.kwargs["data"]
    assert "vad_threshold" not in _form_field_names(form)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (None, 0.0),
        ("", 0.0),
        (0, 0.0),
        (0.4, 0.4),
        ("0.25", 0.25),
        ("not-a-number", 0.0),
        (-0.5, 0.0),
        (1.5, 0.0),
        ("2", 0.0),
    ],
)
def test_parse_vad_threshold(raw, expected: float) -> None:
    """Entity VAD option: non-numeric / out-of-range → 0 (unset)."""
    assert parse_vad_threshold(raw) == expected


# ---------------------------------------------------------------------------
# Options flow: legacy entries + date validation
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_options_flow_legacy_entry_without_new_keys(
    hass: HomeAssistant,
    mock_openai_client: MagicMock,
) -> None:
    """An entry saved before batch-1 options migrates and parent options still work."""
    from custom_components.grok_conversation.config_flow import (
        RECOMMENDED_PARENT_OPTIONS,
    )
    from custom_components.grok_conversation.voice_const import CONF_STT_VAD_THRESHOLD

    # Pre-1.12 options: only keys that existed before search/STT extras
    legacy = {
        CONF_RECOMMENDED: True,
        CONF_CHAT_MODEL: RECOMMENDED_CHAT_MODEL,
        CONF_LIVE_SEARCH: "off",
    }
    entry = MockConfigEntry(
        domain=DOMAIN,
        title="xAI Grok",
        data={"api_key": "test-key"},
        options=legacy,
        version=1,
        minor_version=3,
    )
    entry.add_to_hass(hass)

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
        patch(
            "custom_components.grok_conversation.config_flow.async_list_chat_models",
            return_value=[RECOMMENDED_CHAT_MODEL],
        ),
        patch(
            "custom_components.grok_conversation.config_flow.get_async_client",
            return_value=None,
        ),
    ):
        assert await hass.config_entries.async_setup(entry.entry_id)
        await hass.async_block_till_done()

        # Parent options = voice/budget (STT VAD lives here).
        result = await hass.config_entries.options.async_init(entry.entry_id)
        assert result["type"] == FlowResultType.FORM
        schema_keys = {
            getattr(k, "schema", k) for k in result["data_schema"].schema
        }
        assert CONF_STT_VAD_THRESHOLD in schema_keys
        assert CONF_SEARCH_ALLOWED_DOMAINS not in schema_keys

        result = await hass.config_entries.options.async_configure(
            result["flow_id"],
            dict(RECOMMENDED_PARENT_OPTIONS),
        )
        await hass.async_block_till_done()

        # Conversation subentry holds Assist search filters.
        conv = next(
            s for s in entry.subentries.values() if s.subentry_type == "conversation"
        )
        result = await hass.config_entries.subentries.async_init(
            (entry.entry_id, "conversation"),
            context={"source": "reconfigure", "subentry_id": conv.subentry_id},
        )
        assert result["type"] == FlowResultType.FORM
        schema_keys = {
            getattr(k, "schema", k) for k in result["data_schema"].schema
        }
        assert CONF_SEARCH_ALLOWED_DOMAINS in schema_keys

    assert result["type"] == FlowResultType.FORM
    assert conv.data[CONF_CHAT_MODEL] == RECOMMENDED_CHAT_MODEL


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("user_dates", "error_key"),
    [
        ({CONF_SEARCH_FROM_DATE: "2026-02-30"}, CONF_SEARCH_FROM_DATE),
        ({CONF_SEARCH_TO_DATE: "2026-13-45"}, CONF_SEARCH_TO_DATE),
        (
            {
                CONF_SEARCH_FROM_DATE: "2026-10-01",
                CONF_SEARCH_TO_DATE: "2026-09-01",
            },
            CONF_SEARCH_FROM_DATE,
        ),
    ],
)
async def test_options_flow_rejects_invalid_search_dates(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_openai_client: MagicMock,
    user_dates: dict,
    error_key: str,
) -> None:
    """Invalid calendar dates and reversed ranges show form errors."""
    from tests.conftest import conversation_subentry

    conv = conversation_subentry(mock_config_entry)
    with (
        patch(
            "custom_components.grok_conversation.openai.AsyncOpenAI",
            return_value=mock_openai_client,
        ),
        patch(
            "custom_components.grok_conversation.config_flow.async_list_chat_models",
            return_value=[RECOMMENDED_CHAT_MODEL],
        ),
        patch(
            "custom_components.grok_conversation.config_flow.get_async_client",
            return_value=None,
        ),
    ):
        result = await hass.config_entries.subentries.async_init(
            (mock_config_entry.entry_id, "conversation"),
            context={
                "source": "reconfigure",
                "subentry_id": conv.subentry_id,
            },
        )
        assert result["type"] == FlowResultType.FORM
        payload = {
            **dict(conv.data),
            CONF_RECOMMENDED: True,
            **user_dates,
        }
        result = await hass.config_entries.subentries.async_configure(
            result["flow_id"], payload
        )

    assert result["type"] == FlowResultType.FORM
    assert error_key in result["errors"]
