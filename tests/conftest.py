"""Shared fixtures for Grok Conversation tests."""

from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from homeassistant.const import CONF_API_KEY
from homeassistant.core import HomeAssistant
from homeassistant.setup import async_setup_component

from custom_components.grok_conversation.config_flow import (
    RECOMMENDED_CONVERSATION_OPTIONS,
    RECOMMENDED_PARENT_OPTIONS,
)
from custom_components.grok_conversation.const import (
    DOMAIN,
    RECOMMENDED_AI_TASK_OPTIONS,
)
from ha_testing import HAS_PHACC, MockConfigEntry

# PHACC must be registered via pytest_plugins. Official pytest-homeassistant
# auto-loads through its pytest11 entry point — do not install both packages.
# Presence is detected in ha_testing (fails if both are installed).
if HAS_PHACC:
    pytest_plugins = "pytest_homeassistant_custom_component"


@pytest.fixture
def hass_config_dir(hass_tmp_config_dir: str) -> str:
    """Use a writable temp config dir.

    Official pytest-homeassistant defaults to ``tests/testing_config``, which
    is not created in this repo. HA 2026.12 TTS ``async_init_cache`` then fails
    with ``Cannot write …/tts`` (parent missing), so the TTS platform never
    loads. Both PHACC and pytest-homeassistant provide ``hass_tmp_config_dir``.
    """
    return hass_tmp_config_dir


@pytest.fixture(autouse=True)
def auto_enable_custom_integrations(enable_custom_integrations):
    """Enable custom integrations for all tests."""
    return


@pytest.fixture(autouse=True)
async def setup_ha(hass: HomeAssistant) -> None:
    """Set up the homeassistant component (exposed entities, etc.)."""
    assert await async_setup_component(hass, "homeassistant", {})


@pytest.fixture
def mock_openai_client():
    """Mock openai.AsyncOpenAI used by the integration."""
    client = MagicMock()
    client.platform_headers = MagicMock(return_value={})
    # AsyncOpenAI.models.list is async; keep with_options in sync for callers
    # that still chain it, but await models.list directly in setup/config flow.
    models_list = AsyncMock(
        return_value=MagicMock(data=[MagicMock(id="grok-4.3-latest")])
    )
    client.models.list = models_list
    client.with_options.return_value.models.list = models_list
    client.chat.completions.create = AsyncMock()
    client.responses.create = AsyncMock()
    client.files = MagicMock()
    client.files.create = AsyncMock(
        return_value=MagicMock(id="file_test_uploaded", bytes=12, filename="doc.pdf")
    )
    client.files.delete = AsyncMock()
    return client


def conversation_subentry(entry: MockConfigEntry):
    """Return the first conversation subentry on ``entry``."""
    for sub in entry.subentries.values():
        if sub.subentry_type == "conversation":
            return sub
    raise AssertionError("No conversation subentry on config entry")


def update_conversation_options(
    hass: HomeAssistant, entry: MockConfigEntry, **updates: Any
) -> None:
    """Merge updates into the conversation subentry data."""
    sub = conversation_subentry(entry)
    hass.config_entries.async_update_subentry(
        entry, sub, data={**dict(sub.data), **updates}
    )


@pytest.fixture
async def mock_config_entry(
    hass: HomeAssistant,
    mock_openai_client: MagicMock,
) -> MockConfigEntry:
    """Create a loaded config entry with conversation + AI Task subentries."""
    entry = MockConfigEntry(
        domain=DOMAIN,
        title="xAI Grok",
        data={CONF_API_KEY: "test-key"},
        options=dict(RECOMMENDED_PARENT_OPTIONS),
        version=1,
        minor_version=4,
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

    with (
        patch(
            "custom_components.grok_conversation.openai.AsyncOpenAI",
            return_value=mock_openai_client,
        ),
        patch(
            "custom_components.grok_conversation.config_flow.openai.AsyncOpenAI",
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
            "custom_components.grok_conversation.config_flow.get_async_client",
            return_value=None,
        ),
    ):
        assert await hass.config_entries.async_setup(entry.entry_id)
        await hass.async_block_till_done()

    entry.runtime_data = mock_openai_client
    return entry
