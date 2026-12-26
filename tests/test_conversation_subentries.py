"""Tests for conversation config subentries and minor-4 migration."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

from homeassistant.const import CONF_API_KEY, CONF_LLM_HASS_API, CONF_NAME
from homeassistant.core import HomeAssistant
from homeassistant.data_entry_flow import FlowResultType
from homeassistant.helpers import entity_registry as er
from homeassistant.setup import async_setup_component
from pytest_homeassistant_custom_component.common import MockConfigEntry

from custom_components.grok_conversation.config_flow import (
    RECOMMENDED_CONVERSATION_OPTIONS,
    RECOMMENDED_OPTIONS,
    RECOMMENDED_PARENT_OPTIONS,
)
from custom_components.grok_conversation.const import (
    CONF_CHAT_MODEL,
    CONF_INTERACTION_MODE,
    CONF_LIVE_SEARCH,
    CONF_LIVE_SEARCH_STRATEGY,
    CONF_RECOMMENDED,
    CONF_VISION_MODEL,
    DOMAIN,
    MODE_CHAT_ONLY,
    RECOMMENDED_AI_TASK_OPTIONS,
    RECOMMENDED_CHAT_MODEL,
    RECOMMENDED_VISION_MODEL,
)


def _setup_patches(mock_openai_client: MagicMock):
    from contextlib import ExitStack

    stack = ExitStack()
    stack.enter_context(
        patch(
            "custom_components.grok_conversation.openai.AsyncOpenAI",
            return_value=mock_openai_client,
        )
    )
    stack.enter_context(
        patch(
            "custom_components.grok_conversation.config_flow.openai.AsyncOpenAI",
            return_value=mock_openai_client,
        )
    )
    stack.enter_context(
        patch(
            "custom_components.grok_conversation.async_validate_voice_access",
            return_value=(True, "ok"),
        )
    )
    stack.enter_context(
        patch(
            "custom_components.grok_conversation.get_async_client",
            return_value=None,
        )
    )
    stack.enter_context(
        patch(
            "custom_components.grok_conversation.config_flow.get_async_client",
            return_value=None,
        )
    )
    stack.enter_context(
        patch(
            "custom_components.grok_conversation.config_flow.async_list_chat_models",
            return_value=[RECOMMENDED_CHAT_MODEL],
        )
    )
    return stack


async def test_migrate_v1_flat_entry_to_conversation_subentry(
    hass: HomeAssistant, mock_openai_client: MagicMock
) -> None:
    """Old v1.1 flat options become parent + conversation/AI Task subentries."""
    assert await async_setup_component(hass, "homeassistant", {})
    await hass.async_block_till_done()

    options = {
        **dict(RECOMMENDED_OPTIONS),
        CONF_CHAT_MODEL: "grok-4.3-latest",
        CONF_LIVE_SEARCH: "web",
        CONF_LIVE_SEARCH_STRATEGY: "inline",
        CONF_INTERACTION_MODE: MODE_CHAT_ONLY,
        CONF_VISION_MODEL: "grok-2-vision-1212",  # retired image/vision slug
    }
    entry = MockConfigEntry(
        domain=DOMAIN,
        title="xAI Grok",
        data={CONF_API_KEY: "test-key"},
        options=options,
        version=1,
        minor_version=1,
    )
    entry.add_to_hass(hass)

    registry = er.async_get(hass)
    registry.async_get_or_create(
        "conversation",
        DOMAIN,
        entry.entry_id,
        config_entry=entry,
        suggested_object_id="grok",
    )
    entity_id_before = registry.async_get_entity_id(
        "conversation", DOMAIN, entry.entry_id
    )
    assert entity_id_before is not None

    with _setup_patches(mock_openai_client):
        assert await hass.config_entries.async_setup(entry.entry_id)
        await hass.async_block_till_done()

    assert entry.minor_version == 4
    conv = next(
        s for s in entry.subentries.values() if s.subentry_type == "conversation"
    )
    assert any(s.subentry_type == "ai_task_data" for s in entry.subentries.values())

    # Options preserved on the conversation subentry (retired vision remapped).
    assert conv.data[CONF_CHAT_MODEL] == "grok-4.3-latest"
    assert conv.data[CONF_LIVE_SEARCH] == "web"
    assert conv.data[CONF_LIVE_SEARCH_STRATEGY] == "inline"
    assert conv.data[CONF_INTERACTION_MODE] == MODE_CHAT_ONLY
    assert conv.data[CONF_VISION_MODEL] == RECOMMENDED_VISION_MODEL

    # Parent keeps TTS/STT/budget only.
    assert set(entry.options) <= set(RECOMMENDED_PARENT_OPTIONS)
    assert "enable_tts" in entry.options
    assert CONF_CHAT_MODEL not in entry.options

    # Entity unique_id migrated; entity_id unchanged.
    assert hass.states.get(entity_id_before) is not None
    assert (
        registry.async_get_entity_id("conversation", DOMAIN, conv.subentry_id)
        == entity_id_before
    )
    assert registry.async_get_entity_id("conversation", DOMAIN, entry.entry_id) is None


async def test_migrate_preserves_existing_conversation_subentry(
    hass: HomeAssistant, mock_openai_client: MagicMock
) -> None:
    """Minor-3 entry that already has a conversation subentry stays intact."""
    assert await async_setup_component(hass, "homeassistant", {})
    await hass.async_block_till_done()

    custom = {
        **dict(RECOMMENDED_CONVERSATION_OPTIONS),
        CONF_CHAT_MODEL: "grok-4.5",
        CONF_LIVE_SEARCH: "full",
    }
    entry = MockConfigEntry(
        domain=DOMAIN,
        title="xAI Grok",
        data={CONF_API_KEY: "test-key"},
        options=dict(RECOMMENDED_OPTIONS),
        version=1,
        minor_version=3,
        subentries_data=[
            {
                "subentry_type": "conversation",
                "title": "Custom Assist",
                "data": custom,
                "unique_id": None,
            },
            {
                "subentry_type": "ai_task_data",
                "title": "Grok AI Task",
                "data": dict(RECOMMENDED_AI_TASK_OPTIONS),
                "unique_id": None,
            },
        ],
    )
    entry.add_to_hass(hass)

    with _setup_patches(mock_openai_client):
        assert await hass.config_entries.async_setup(entry.entry_id)
        await hass.async_block_till_done()

    assert entry.minor_version == 4
    convs = [
        s for s in entry.subentries.values() if s.subentry_type == "conversation"
    ]
    assert len(convs) == 1
    assert convs[0].title == "Custom Assist"
    assert convs[0].data[CONF_CHAT_MODEL] == "grok-4.5"
    assert convs[0].data[CONF_LIVE_SEARCH] == "full"


async def test_migrate_recovers_interrupted_conversation_entity_move(
    hass: HomeAssistant, mock_openai_client: MagicMock
) -> None:
    """Subentry already present but entity still on entry_id is reminted.

    Simulates a crash after ``async_add_subentry`` but before unique_id
    remapping / minor_version bump — the next setup must not leave a
    duplicate ``conversation.*_2`` while orphaning the original entity_id.
    """
    assert await async_setup_component(hass, "homeassistant", {})
    await hass.async_block_till_done()

    entry = MockConfigEntry(
        domain=DOMAIN,
        title="xAI Grok",
        data={CONF_API_KEY: "test-key"},
        options=dict(RECOMMENDED_OPTIONS),
        version=1,
        minor_version=3,
        subentries_data=[
            {
                "subentry_type": "conversation",
                "title": "Grok Conversation",
                "data": dict(RECOMMENDED_CONVERSATION_OPTIONS),
                "unique_id": None,
            },
            {
                "subentry_type": "ai_task_data",
                "title": "Grok AI Task",
                "data": dict(RECOMMENDED_AI_TASK_OPTIONS),
                "unique_id": None,
            },
        ],
    )
    entry.add_to_hass(hass)

    registry = er.async_get(hass)
    registry.async_get_or_create(
        "conversation",
        DOMAIN,
        entry.entry_id,
        config_entry=entry,
        suggested_object_id="xai_grok",
    )
    entity_id_before = registry.async_get_entity_id(
        "conversation", DOMAIN, entry.entry_id
    )
    assert entity_id_before is not None

    with _setup_patches(mock_openai_client):
        assert await hass.config_entries.async_setup(entry.entry_id)
        await hass.async_block_till_done()

    assert entry.minor_version == 4
    conv = next(
        s for s in entry.subentries.values() if s.subentry_type == "conversation"
    )
    assert (
        registry.async_get_entity_id("conversation", DOMAIN, conv.subentry_id)
        == entity_id_before
    )
    assert registry.async_get_entity_id("conversation", DOMAIN, entry.entry_id) is None
    our_conversation = [
        ent
        for ent in registry.entities.values()
        if ent.domain == "conversation" and ent.platform == DOMAIN
    ]
    assert len(our_conversation) == 1
    assert our_conversation[0].entity_id == entity_id_before
    assert our_conversation[0].unique_id == conv.subentry_id
    assert our_conversation[0].config_subentry_id == conv.subentry_id
    assert hass.states.get(entity_id_before) is not None


async def test_conversation_subentry_create_and_reconfigure(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_openai_client: MagicMock,
) -> None:
    """Subentry flow can add and reconfigure a conversation agent."""
    with _setup_patches(mock_openai_client):
        result = await hass.config_entries.subentries.async_init(
            (mock_config_entry.entry_id, "conversation"),
            context={"source": "user"},
        )
        assert result["type"] == FlowResultType.FORM

        result = await hass.config_entries.subentries.async_configure(
            result["flow_id"],
            {
                CONF_NAME: "Kitchen Grok",
                CONF_CHAT_MODEL: RECOMMENDED_CHAT_MODEL,
                CONF_RECOMMENDED: True,
                CONF_INTERACTION_MODE: MODE_CHAT_ONLY,
                CONF_LIVE_SEARCH: "web",
                CONF_LIVE_SEARCH_STRATEGY: "inline",
            },
        )
        await hass.async_block_till_done()

    assert result["type"] == FlowResultType.CREATE_ENTRY
    assert result["title"] == "Kitchen Grok"

    subentry = next(
        s for s in mock_config_entry.subentries.values() if s.title == "Kitchen Grok"
    )
    assert subentry.data[CONF_LIVE_SEARCH] == "web"
    assert subentry.data[CONF_LIVE_SEARCH_STRATEGY] == "inline"

    with _setup_patches(mock_openai_client):
        result = await hass.config_entries.subentries.async_init(
            (mock_config_entry.entry_id, "conversation"),
            context={
                "source": "reconfigure",
                "subentry_id": subentry.subentry_id,
            },
        )
        assert result["type"] == FlowResultType.FORM
        result = await hass.config_entries.subentries.async_configure(
            result["flow_id"],
            {
                CONF_CHAT_MODEL: RECOMMENDED_CHAT_MODEL,
                CONF_RECOMMENDED: True,
                CONF_INTERACTION_MODE: MODE_CHAT_ONLY,
                CONF_LIVE_SEARCH: "full",
                CONF_LIVE_SEARCH_STRATEGY: "presearch",
                CONF_LLM_HASS_API: ["none"],
            },
        )
        await hass.async_block_till_done()

    updated = mock_config_entry.subentries[subentry.subentry_id]
    assert updated.data[CONF_LIVE_SEARCH] == "full"
    assert updated.data[CONF_LIVE_SEARCH_STRATEGY] == "presearch"


async def test_ha_2026_7_subentry_apis_present() -> None:
    """ConfigSubentry / ConfigSubentryFlow exist on the HA 2026.7+ API surface."""
    from homeassistant.config_entries import (
        ConfigSubentry,
        ConfigSubentryFlow,
        ConfigFlow,
    )

    assert ConfigSubentry is not None
    assert ConfigSubentryFlow is not None
    assert hasattr(ConfigFlow, "async_get_supported_subentry_types")


async def test_migrate_rewrites_device_keeps_voice_unique_ids(
    hass: HomeAssistant, mock_openai_client: MagicMock
) -> None:
    """Device identifiers move to the conversation subentry; TTS/STT ids stay."""
    from homeassistant.helpers import device_registry as dr

    from custom_components.grok_conversation.voice_const import (
        CONF_STT_KEYTERMS,
        CONF_STT_VAD_THRESHOLD,
        CONF_TTS_VOICE,
    )
    from custom_components.grok_conversation.const import (
        CONF_BUDGET_WARN_USD,
        CONF_SEARCH_ALLOWED_DOMAINS,
        CONF_SEARCH_EXCLUDED_X_HANDLES,
        CONF_SEARCH_FROM_DATE,
    )

    assert await async_setup_component(hass, "homeassistant", {})
    await hass.async_block_till_done()

    options = {
        **dict(RECOMMENDED_OPTIONS),
        CONF_CHAT_MODEL: "grok-4.3-latest",
        CONF_LIVE_SEARCH: "web",
        CONF_LIVE_SEARCH_STRATEGY: "inline",
        CONF_SEARCH_ALLOWED_DOMAINS: "docs.x.ai",
        CONF_SEARCH_EXCLUDED_X_HANDLES: "spam",
        CONF_SEARCH_FROM_DATE: "2026-01-01",
        CONF_STT_KEYTERMS: "living room, kitchen",
        CONF_STT_VAD_THRESHOLD: 0.4,
        CONF_TTS_VOICE: "eve",
        CONF_BUDGET_WARN_USD: 5.0,
    }
    entry = MockConfigEntry(
        domain=DOMAIN,
        title="xAI Grok",
        data={CONF_API_KEY: "device-migrate-key"},
        options=options,
        version=1,
        minor_version=3,
    )
    entry.add_to_hass(hass)

    device_registry = dr.async_get(hass)
    device = device_registry.async_get_or_create(
        config_entry_id=entry.entry_id,
        identifiers={(DOMAIN, entry.entry_id)},
        manufacturer="xAI",
        model="Grok",
        name="xAI Grok",
        entry_type=dr.DeviceEntryType.SERVICE,
    )
    device_registry.async_update_device(
        device.id, name_by_user="Living Room Grok"
    )
    device_id_before = device.id

    registry = er.async_get(hass)
    registry.async_get_or_create(
        "conversation",
        DOMAIN,
        entry.entry_id,
        config_entry=entry,
        device_id=device_id_before,
        suggested_object_id="xai_grok",
    )

    with _setup_patches(mock_openai_client):
        assert await hass.config_entries.async_setup(entry.entry_id)
        await hass.async_block_till_done()

    conv = next(
        s for s in entry.subentries.values() if s.subentry_type == "conversation"
    )
    device_after = device_registry.async_get(device_id_before)
    assert device_after is not None
    assert (DOMAIN, conv.subentry_id) in device_after.identifiers
    assert (DOMAIN, entry.entry_id) not in device_after.identifiers
    assert device_after.name_by_user == "Living Room Grok"
    # HA 2026.10+: config_subentry_id; older builds expose config_entries_subentries.
    subentry_id_on_device = getattr(device_after, "config_subentry_id", None)
    if subentry_id_on_device is not None:
        assert subentry_id_on_device == conv.subentry_id
    else:
        assert device_after.config_entries_subentries.get(entry.entry_id) == {
            conv.subentry_id
        }

    # Assist filters landed on the conversation subentry; STT/TTS/budget on parent.
    assert conv.data[CONF_SEARCH_ALLOWED_DOMAINS] == "docs.x.ai"
    assert conv.data[CONF_SEARCH_EXCLUDED_X_HANDLES] == "spam"
    assert conv.data[CONF_SEARCH_FROM_DATE] == "2026-01-01"
    assert conv.data[CONF_LIVE_SEARCH_STRATEGY] == "inline"
    assert entry.options[CONF_STT_KEYTERMS] == "living room, kitchen"
    assert entry.options[CONF_STT_VAD_THRESHOLD] == 0.4
    assert entry.options[CONF_TTS_VOICE] == "eve"
    assert entry.options[CONF_BUDGET_WARN_USD] == 5.0

    # Voice / sensor unique_ids remain keyed by parent entry_id.
    assert registry.async_get_entity_id("tts", DOMAIN, f"{entry.entry_id}_tts")
    assert registry.async_get_entity_id("stt", DOMAIN, f"{entry.entry_id}_stt")
    assert registry.async_get_entity_id(
        "sensor", DOMAIN, f"{entry.entry_id}_cached_tokens"
    )


async def test_migrate_skips_device_rewrite_on_identifier_collision(
    hass: HomeAssistant, mock_openai_client: MagicMock
) -> None:
    """Collision on (DOMAIN, subentry_id) skips rewrite; migration still finishes."""
    from homeassistant.helpers import device_registry as dr

    assert await async_setup_component(hass, "homeassistant", {})
    await hass.async_block_till_done()

    entry = MockConfigEntry(
        domain=DOMAIN,
        title="xAI Grok",
        data={CONF_API_KEY: "collision-key"},
        options=dict(RECOMMENDED_OPTIONS),
        version=1,
        minor_version=3,
        subentries_data=[
            {
                "subentry_type": "conversation",
                "title": "Grok Conversation",
                "data": dict(RECOMMENDED_CONVERSATION_OPTIONS),
                "unique_id": None,
            },
            {
                "subentry_type": "ai_task_data",
                "title": "Grok AI Task",
                "data": dict(RECOMMENDED_AI_TASK_OPTIONS),
                "unique_id": None,
            },
        ],
    )
    entry.add_to_hass(hass)
    conv = next(
        s for s in entry.subentries.values() if s.subentry_type == "conversation"
    )

    device_registry = dr.async_get(hass)
    old_device = device_registry.async_get_or_create(
        config_entry_id=entry.entry_id,
        identifiers={(DOMAIN, entry.entry_id)},
        manufacturer="xAI",
        model="Grok",
        name="Old shared",
        entry_type=dr.DeviceEntryType.SERVICE,
    )
    # Target identifier already taken (e.g. prior remint or forced re-run).
    colliding = device_registry.async_get_or_create(
        config_entry_id=entry.entry_id,
        identifiers={(DOMAIN, conv.subentry_id)},
        manufacturer="xAI",
        model="Grok",
        name="Already reminted",
        entry_type=dr.DeviceEntryType.SERVICE,
    )
    assert colliding.id != old_device.id

    registry = er.async_get(hass)
    registry.async_get_or_create(
        "conversation",
        DOMAIN,
        entry.entry_id,
        config_entry=entry,
        device_id=old_device.id,
        suggested_object_id="xai_grok",
    )

    with _setup_patches(mock_openai_client):
        assert await hass.config_entries.async_setup(entry.entry_id)
        await hass.async_block_till_done()

    from homeassistant.config_entries import ConfigEntryState

    assert entry.minor_version == 4
    assert entry.state is ConfigEntryState.LOADED
    # Old device kept its entry_id identifier; colliding device untouched.
    old_after = device_registry.async_get(old_device.id)
    assert old_after is not None
    assert (DOMAIN, entry.entry_id) in old_after.identifiers
    collide_after = device_registry.async_get(colliding.id)
    assert collide_after is not None
    assert (DOMAIN, conv.subentry_id) in collide_after.identifiers
    assert (
        registry.async_get_entity_id("conversation", DOMAIN, conv.subentry_id)
        is not None
    )


async def test_config_flow_aborts_duplicate_api_key(
    hass: HomeAssistant, mock_openai_client: MagicMock
) -> None:
    """Second parent with the same API key is rejected."""
    from homeassistant.config_entries import SOURCE_USER
    from homeassistant.data_entry_flow import FlowResultType

    assert await async_setup_component(hass, "homeassistant", {})
    await hass.async_block_till_done()

    existing = MockConfigEntry(
        domain=DOMAIN,
        title="xAI Grok",
        data={CONF_API_KEY: "same-key"},
        options=dict(RECOMMENDED_PARENT_OPTIONS),
        version=1,
        minor_version=4,
        unique_id="already",
        subentries_data=[
            {
                "subentry_type": "conversation",
                "title": "Grok Conversation",
                "data": dict(RECOMMENDED_CONVERSATION_OPTIONS),
                "unique_id": None,
            }
        ],
    )
    existing.add_to_hass(hass)

    with (
        patch(
            "custom_components.grok_conversation.config_flow.validate_input",
            return_value={"voice_ok": True, "voice_detail": "ok"},
        ),
        patch(
            "custom_components.grok_conversation.config_flow.api_key_unique_id",
            return_value="already",
        ),
    ):
        result = await hass.config_entries.flow.async_init(
            DOMAIN, context={"source": SOURCE_USER}
        )
        result = await hass.config_entries.flow.async_configure(
            result["flow_id"], {CONF_API_KEY: "same-key"}
        )

    assert result["type"] == FlowResultType.ABORT
    assert result["reason"] == "already_configured"


async def test_conversation_options_deterministic_and_selectors(
    hass: HomeAssistant, mock_config_entry: MockConfigEntry
) -> None:
    """Default picks lowest subentry_id; entity/subentry overrides win."""
    from custom_components.grok_conversation import conversation_options

    first = next(
        s
        for s in mock_config_entry.subentries.values()
        if s.subentry_type == "conversation"
    )
    # Add a second conversation with a higher/lower id by creating via API.
    from homeassistant.config_entries import ConfigSubentry
    from types import MappingProxyType

    hass.config_entries.async_add_subentry(
        mock_config_entry,
        ConfigSubentry(
            data=MappingProxyType(
                {
                    **dict(RECOMMENDED_CONVERSATION_OPTIONS),
                    CONF_CHAT_MODEL: "grok-kitchen",
                }
            ),
            subentry_type="conversation",
            title="Kitchen",
            unique_id=None,
        ),
    )
    convs = sorted(
        (
            s
            for s in mock_config_entry.subentries.values()
            if s.subentry_type == "conversation"
        ),
        key=lambda s: s.subentry_id,
    )
    assert len(convs) == 2
    default = conversation_options(mock_config_entry)
    assert default[CONF_CHAT_MODEL] == convs[0].data[CONF_CHAT_MODEL]

    picked = conversation_options(
        mock_config_entry, conversation_subentry_id=convs[1].subentry_id
    )
    assert picked[CONF_CHAT_MODEL] == convs[1].data[CONF_CHAT_MODEL]

    entity_id = er.async_get(hass).async_get_entity_id(
        "conversation", DOMAIN, first.subentry_id
    )
    assert entity_id is not None
    via_entity = conversation_options(
        mock_config_entry, hass=hass, conversation_entity_id=entity_id
    )
    assert via_entity[CONF_CHAT_MODEL] == first.data[CONF_CHAT_MODEL]
