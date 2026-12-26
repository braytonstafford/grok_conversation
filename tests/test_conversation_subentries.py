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
