"""API key validation and reauth flow (#77)."""

from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import openai
import pytest
from homeassistant.config_entries import SOURCE_REAUTH, SOURCE_USER, ConfigEntryState
from homeassistant.const import CONF_API_KEY
from homeassistant.core import HomeAssistant
from homeassistant.data_entry_flow import FlowResultType
from homeassistant.exceptions import ConfigEntryAuthFailed, ConfigEntryNotReady
from homeassistant.setup import async_setup_component
from pytest_homeassistant_custom_component.common import MockConfigEntry

from custom_components.grok_conversation import async_setup_entry
from custom_components.grok_conversation.api_helpers import is_xai_auth_error
from custom_components.grok_conversation.config_flow import (
    RECOMMENDED_CONVERSATION_OPTIONS,
    RECOMMENDED_PARENT_OPTIONS,
    api_key_unique_id,
    validate_input,
)
from custom_components.grok_conversation.const import (
    DOMAIN,
    RECOMMENDED_AI_TASK_OPTIONS,
)

MODELS_OK = {
    "object": "list",
    "data": [{"id": "grok-4.3-latest", "object": "model"}],
}

# Live xAI shape for a rejected key on GET /v1/models (HTTP 400).
XAI_INVALID_KEY_400 = {
    "code": "invalid-argument",
    "error": "Incorrect API key provided. Please check your credentials.",
}

XAI_OTHER_400 = {
    "code": "invalid-argument",
    "error": "model foo does not exist",
}

XAI_FORBIDDEN_403 = {
    "error": {
        "message": "Your team does not have permission to use this resource.",
        "type": "permission_error",
    }
}


def _models_transport(
    *,
    status: int = 200,
    body: dict[str, Any] | None = None,
    connect_error: bool = False,
) -> tuple[httpx.AsyncClient, list[httpx.Request]]:
    """Build an AsyncClient whose transport records /models calls."""
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if connect_error:
            raise httpx.ConnectError("connection failed", request=request)
        if status == 401:
            return httpx.Response(
                401,
                json={
                    "error": {
                        "message": "Incorrect API key",
                        "type": "invalid_request_error",
                        "code": "invalid_api_key",
                    }
                },
                request=request,
            )
        if status != 200:
            return httpx.Response(
                status,
                json=body or {"error": {"message": "error"}},
                request=request,
            )
        return httpx.Response(200, json=body or MODELS_OK, request=request)

    # Do not set base_url here — AsyncOpenAI supplies https://api.x.ai/v1.
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return client, requests


def _models_request_count(requests: list[httpx.Request]) -> int:
    """Count GET /models (or /v1/models) requests."""
    count = 0
    for req in requests:
        path = req.url.path.rstrip("/")
        if path.endswith("/models") and req.method == "GET":
            count += 1
    return count


def _mock_openai_client(*, api_key: str = "test-key") -> MagicMock:
    """Sync-safe mock used when we only need setup to succeed."""
    client = MagicMock()
    client.api_key = api_key
    client.platform_headers = MagicMock(return_value={})
    client.models.list = AsyncMock(
        return_value=MagicMock(data=[MagicMock(id="grok-4.3-latest")])
    )
    return client


def _parent_entry(
    *,
    api_key: str,
    unique_id: str | None = None,
    extra_data: dict[str, Any] | None = None,
    with_subentries: bool = True,
) -> MockConfigEntry:
    """Build a parent config entry used by setup/reauth tests."""
    data: dict[str, Any] = {CONF_API_KEY: api_key}
    if extra_data:
        data.update(extra_data)
    kwargs: dict[str, Any] = {
        "domain": DOMAIN,
        "title": "xAI Grok",
        "data": data,
        "options": dict(RECOMMENDED_PARENT_OPTIONS),
        "version": 1,
        "minor_version": 4,
        "unique_id": unique_id or api_key_unique_id(api_key),
    }
    if with_subentries:
        kwargs["subentries_data"] = [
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
        ]
    return MockConfigEntry(**kwargs)


@pytest.fixture
async def hass_ready(hass: HomeAssistant) -> HomeAssistant:
    """Ensure the homeassistant component is set up."""
    assert await async_setup_component(hass, "homeassistant", {})
    return hass


def test_is_xai_auth_error_classifier() -> None:
    """Shared classifier covers 401/403 and xAI's 400 invalid-key message."""
    assert is_xai_auth_error(
        openai.AuthenticationError(
            message="auth",
            response=httpx.Response(401, request=httpx.Request("GET", "https://x")),
            body={"message": "bad"},
        )
    )
    assert is_xai_auth_error(
        openai.PermissionDeniedError(
            message="denied",
            response=httpx.Response(403, request=httpx.Request("GET", "https://x")),
            body={"message": "denied"},
        )
    )
    bad_key = openai.BadRequestError(
        message="Error code: 400",
        response=httpx.Response(400, request=httpx.Request("GET", "https://x")),
        body="Incorrect API key provided. Please check your credentials.",
    )
    assert is_xai_auth_error(bad_key)
    other_400 = openai.BadRequestError(
        message="Error code: 400",
        response=httpx.Response(400, request=httpx.Request("GET", "https://x")),
        body="model foo does not exist",
    )
    assert not is_xai_auth_error(other_400)
    assert not is_xai_auth_error(openai.APIConnectionError(request=httpx.Request("GET", "https://x")))


async def test_validate_input_sends_models_request(
    hass_ready: HomeAssistant,
) -> None:
    """AC-1: config-flow validate_input awaits models.list (real SDK + transport)."""
    http_client, requests = _models_transport()

    with (
        patch(
            "custom_components.grok_conversation.config_flow.get_async_client",
            return_value=http_client,
        ),
        patch(
            "custom_components.grok_conversation.config_flow.async_validate_voice_access",
            return_value=(True, "ok"),
        ),
    ):
        info = await validate_input(hass_ready, {CONF_API_KEY: "sk-valid"})

    assert info == {"voice_ok": True, "voice_detail": "ok"}
    assert _models_request_count(requests) == 1
    await http_client.aclose()


@pytest.mark.parametrize(
    ("status", "body"),
    [
        (401, None),
        (400, XAI_INVALID_KEY_400),
        (403, XAI_FORBIDDEN_403),
    ],
)
async def test_config_flow_invalid_auth(
    hass_ready: HomeAssistant,
    status: int,
    body: dict[str, Any] | None,
) -> None:
    """AC-2: 401, xAI 400 invalid-key, and 403 show invalid_auth."""
    http_client, requests = _models_transport(status=status, body=body)

    with (
        patch(
            "custom_components.grok_conversation.config_flow.get_async_client",
            return_value=http_client,
        ),
        patch(
            "custom_components.grok_conversation.config_flow.async_validate_voice_access",
            return_value=(True, "ok"),
        ),
    ):
        result = await hass_ready.config_entries.flow.async_init(
            DOMAIN, context={"source": SOURCE_USER}
        )
        result = await hass_ready.config_entries.flow.async_configure(
            result["flow_id"], {CONF_API_KEY: "sk-bad"}
        )

    assert result["type"] == FlowResultType.FORM
    assert result["errors"] == {"base": "invalid_auth"}
    assert _models_request_count(requests) == 1
    await http_client.aclose()


async def test_config_flow_other_400_is_unknown(
    hass_ready: HomeAssistant,
) -> None:
    """A non-auth 400 must not be treated as invalid_auth."""
    http_client, requests = _models_transport(status=400, body=XAI_OTHER_400)

    with (
        patch(
            "custom_components.grok_conversation.config_flow.get_async_client",
            return_value=http_client,
        ),
        patch(
            "custom_components.grok_conversation.config_flow.async_validate_voice_access",
            return_value=(True, "ok"),
        ),
    ):
        result = await hass_ready.config_entries.flow.async_init(
            DOMAIN, context={"source": SOURCE_USER}
        )
        result = await hass_ready.config_entries.flow.async_configure(
            result["flow_id"], {CONF_API_KEY: "sk-test"}
        )

    assert result["type"] == FlowResultType.FORM
    assert result["errors"] == {"base": "unknown"}
    assert _models_request_count(requests) == 1
    await http_client.aclose()


async def test_config_flow_cannot_connect(
    hass_ready: HomeAssistant,
) -> None:
    """AC-2: connection failure shows cannot_connect."""
    http_client, requests = _models_transport(connect_error=True)

    with (
        patch(
            "custom_components.grok_conversation.config_flow.get_async_client",
            return_value=http_client,
        ),
        patch(
            "custom_components.grok_conversation.config_flow.async_validate_voice_access",
            return_value=(True, "ok"),
        ),
    ):
        result = await hass_ready.config_entries.flow.async_init(
            DOMAIN, context={"source": SOURCE_USER}
        )
        result = await hass_ready.config_entries.flow.async_configure(
            result["flow_id"], {CONF_API_KEY: "sk-test"}
        )

    assert result["type"] == FlowResultType.FORM
    assert result["errors"] == {"base": "cannot_connect"}
    # OpenAI SDK retries connect failures by default.
    assert _models_request_count(requests) >= 1
    await http_client.aclose()


async def test_setup_sends_models_request(
    hass_ready: HomeAssistant,
) -> None:
    """AC-1: setup awaits models.list via real SDK + MockTransport."""
    http_client, requests = _models_transport()
    entry = _parent_entry(api_key="sk-valid")
    entry.add_to_hass(hass_ready)

    with (
        patch(
            "custom_components.grok_conversation.get_async_client",
            return_value=http_client,
        ),
        patch(
            "custom_components.grok_conversation.async_validate_voice_access",
            return_value=(True, "ok"),
        ),
    ):
        assert await hass_ready.config_entries.async_setup(entry.entry_id)
        await hass_ready.async_block_till_done()

    assert entry.state is ConfigEntryState.LOADED
    assert _models_request_count(requests) == 1
    await http_client.aclose()


@pytest.mark.parametrize(
    ("status", "body"),
    [
        (401, None),
        (400, XAI_INVALID_KEY_400),
        (403, XAI_FORBIDDEN_403),
    ],
)
async def test_setup_auth_failed_raises(
    hass_ready: HomeAssistant,
    status: int,
    body: dict[str, Any] | None,
) -> None:
    """AC-3: 401 / xAI 400 invalid-key / 403 raise ConfigEntryAuthFailed."""
    http_client, requests = _models_transport(status=status, body=body)
    entry = _parent_entry(api_key="sk-bad", with_subentries=False)
    entry.add_to_hass(hass_ready)

    with patch(
        "custom_components.grok_conversation.get_async_client",
        return_value=http_client,
    ):
        with pytest.raises(ConfigEntryAuthFailed):
            await async_setup_entry(hass_ready, entry)

    assert _models_request_count(requests) == 1
    await http_client.aclose()


async def test_setup_other_400_is_not_ready(
    hass_ready: HomeAssistant,
) -> None:
    """A non-auth 400 at setup must raise ConfigEntryNotReady, not AuthFailed."""
    http_client, requests = _models_transport(status=400, body=XAI_OTHER_400)
    entry = _parent_entry(api_key="sk-test", with_subentries=False)
    entry.add_to_hass(hass_ready)

    with patch(
        "custom_components.grok_conversation.get_async_client",
        return_value=http_client,
    ):
        with pytest.raises(ConfigEntryNotReady):
            await async_setup_entry(hass_ready, entry)

    assert _models_request_count(requests) == 1
    await http_client.aclose()


async def test_setup_not_ready_on_openai_error(
    hass_ready: HomeAssistant,
) -> None:
    """AC-3: network / OpenAI errors still raise ConfigEntryNotReady."""
    http_client, requests = _models_transport(connect_error=True)
    entry = _parent_entry(api_key="sk-test", with_subentries=False)
    entry.add_to_hass(hass_ready)

    with patch(
        "custom_components.grok_conversation.get_async_client",
        return_value=http_client,
    ):
        with pytest.raises(ConfigEntryNotReady):
            await async_setup_entry(hass_ready, entry)

    # OpenAI SDK retries connect failures by default.
    assert _models_request_count(requests) >= 1
    await http_client.aclose()


async def test_reauth_replaces_key_and_reloads(
    hass_ready: HomeAssistant,
) -> None:
    """AC-3: reauth updates the key and reloads; extra data and client key survive."""
    http_client, requests = _models_transport()
    old_key = "sk-old"
    new_key = "sk-new"
    entry = _parent_entry(
        api_key=old_key,
        extra_data={"extra_marker": "keep-me"},
    )
    entry.add_to_hass(hass_ready)

    # Initial load with a mock client so platforms exist.
    mock_client = _mock_openai_client(api_key=old_key)
    with (
        patch(
            "custom_components.grok_conversation.openai.AsyncOpenAI",
            return_value=mock_client,
        ),
        patch(
            "custom_components.grok_conversation.get_async_client",
            return_value=None,
        ),
        patch(
            "custom_components.grok_conversation.async_validate_voice_access",
            return_value=(True, "ok"),
        ),
    ):
        assert await hass_ready.config_entries.async_setup(entry.entry_id)
        await hass_ready.async_block_till_done()

    subentry_ids_before = set(entry.subentries)

    # Reauth validate + reload both use the real SDK against MockTransport.
    with (
        patch(
            "custom_components.grok_conversation.config_flow.get_async_client",
            return_value=http_client,
        ),
        patch(
            "custom_components.grok_conversation.config_flow.async_validate_voice_access",
            return_value=(True, "ok"),
        ),
        patch(
            "custom_components.grok_conversation.get_async_client",
            return_value=http_client,
        ),
        patch(
            "custom_components.grok_conversation.async_validate_voice_access",
            return_value=(True, "ok"),
        ),
    ):
        result = await hass_ready.config_entries.flow.async_init(
            DOMAIN,
            context={
                "source": SOURCE_REAUTH,
                "entry_id": entry.entry_id,
                "unique_id": entry.unique_id,
            },
            data=entry.data,
        )
        assert result["type"] == FlowResultType.FORM
        assert result["step_id"] == "reauth_confirm"

        result = await hass_ready.config_entries.flow.async_configure(
            result["flow_id"], {CONF_API_KEY: new_key}
        )
        await hass_ready.async_block_till_done()

    assert result["type"] == FlowResultType.ABORT
    assert result["reason"] == "reauth_successful"
    assert entry.data[CONF_API_KEY] == new_key
    assert entry.data["extra_marker"] == "keep-me"
    assert entry.unique_id == api_key_unique_id(new_key)
    assert set(entry.subentries) == subentry_ids_before
    assert entry.state is ConfigEntryState.LOADED
    assert isinstance(entry.runtime_data, openai.AsyncOpenAI)
    assert entry.runtime_data.api_key == new_key
    # validate_input plus at least one setup reload (update listeners may
    # trigger an extra reload) — each hits models.list.
    assert _models_request_count(requests) >= 2
    await http_client.aclose()


@pytest.mark.parametrize(
    ("status", "body"),
    [
        (401, None),
        (400, XAI_INVALID_KEY_400),
        (403, XAI_FORBIDDEN_403),
    ],
)
async def test_reauth_invalid_auth_keeps_entry(
    hass_ready: HomeAssistant,
    status: int,
    body: dict[str, Any] | None,
) -> None:
    """Reauth rejected keys show invalid_auth and leave the entry unchanged."""
    http_client, requests = _models_transport(status=status, body=body)
    old_key = "sk-old"
    entry = _parent_entry(
        api_key=old_key,
        extra_data={"extra_marker": "keep-me"},
    )
    entry.add_to_hass(hass_ready)

    mock_client = _mock_openai_client(api_key=old_key)
    with (
        patch(
            "custom_components.grok_conversation.openai.AsyncOpenAI",
            return_value=mock_client,
        ),
        patch(
            "custom_components.grok_conversation.get_async_client",
            return_value=None,
        ),
        patch(
            "custom_components.grok_conversation.async_validate_voice_access",
            return_value=(True, "ok"),
        ),
    ):
        assert await hass_ready.config_entries.async_setup(entry.entry_id)
        await hass_ready.async_block_till_done()

    with (
        patch(
            "custom_components.grok_conversation.config_flow.get_async_client",
            return_value=http_client,
        ),
        patch(
            "custom_components.grok_conversation.config_flow.async_validate_voice_access",
            return_value=(True, "ok"),
        ),
    ):
        result = await hass_ready.config_entries.flow.async_init(
            DOMAIN,
            context={
                "source": SOURCE_REAUTH,
                "entry_id": entry.entry_id,
                "unique_id": entry.unique_id,
            },
            data=entry.data,
        )
        result = await hass_ready.config_entries.flow.async_configure(
            result["flow_id"], {CONF_API_KEY: "sk-bad"}
        )

    assert result["type"] == FlowResultType.FORM
    assert result["errors"] == {"base": "invalid_auth"}
    assert entry.data[CONF_API_KEY] == old_key
    assert entry.data["extra_marker"] == "keep-me"
    assert entry.unique_id == api_key_unique_id(old_key)
    assert _models_request_count(requests) == 1
    await http_client.aclose()


async def test_reauth_cannot_connect_keeps_entry(
    hass_ready: HomeAssistant,
) -> None:
    """Reauth connection failure shows cannot_connect and leaves the entry."""
    http_client, requests = _models_transport(connect_error=True)
    old_key = "sk-old"
    entry = _parent_entry(
        api_key=old_key,
        extra_data={"extra_marker": "keep-me"},
    )
    entry.add_to_hass(hass_ready)

    mock_client = _mock_openai_client(api_key=old_key)
    with (
        patch(
            "custom_components.grok_conversation.openai.AsyncOpenAI",
            return_value=mock_client,
        ),
        patch(
            "custom_components.grok_conversation.get_async_client",
            return_value=None,
        ),
        patch(
            "custom_components.grok_conversation.async_validate_voice_access",
            return_value=(True, "ok"),
        ),
    ):
        assert await hass_ready.config_entries.async_setup(entry.entry_id)
        await hass_ready.async_block_till_done()

    with (
        patch(
            "custom_components.grok_conversation.config_flow.get_async_client",
            return_value=http_client,
        ),
        patch(
            "custom_components.grok_conversation.config_flow.async_validate_voice_access",
            return_value=(True, "ok"),
        ),
    ):
        result = await hass_ready.config_entries.flow.async_init(
            DOMAIN,
            context={
                "source": SOURCE_REAUTH,
                "entry_id": entry.entry_id,
                "unique_id": entry.unique_id,
            },
            data=entry.data,
        )
        result = await hass_ready.config_entries.flow.async_configure(
            result["flow_id"], {CONF_API_KEY: "sk-new"}
        )

    assert result["type"] == FlowResultType.FORM
    assert result["errors"] == {"base": "cannot_connect"}
    assert entry.data[CONF_API_KEY] == old_key
    assert entry.data["extra_marker"] == "keep-me"
    assert _models_request_count(requests) >= 1
    await http_client.aclose()


async def test_reauth_rejects_duplicate_key(
    hass_ready: HomeAssistant,
) -> None:
    """Reauth aborts when another entry already uses the new key/unique_id."""
    http_client, requests = _models_transport()
    entry = _parent_entry(api_key="sk-old")
    other = _parent_entry(api_key="sk-taken")
    entry.add_to_hass(hass_ready)
    other.add_to_hass(hass_ready)

    mock_client = _mock_openai_client(api_key="sk-old")
    with (
        patch(
            "custom_components.grok_conversation.openai.AsyncOpenAI",
            return_value=mock_client,
        ),
        patch(
            "custom_components.grok_conversation.get_async_client",
            return_value=None,
        ),
        patch(
            "custom_components.grok_conversation.async_validate_voice_access",
            return_value=(True, "ok"),
        ),
    ):
        assert await hass_ready.config_entries.async_setup(entry.entry_id)
        await hass_ready.async_block_till_done()

    with (
        patch(
            "custom_components.grok_conversation.config_flow.get_async_client",
            return_value=http_client,
        ),
        patch(
            "custom_components.grok_conversation.config_flow.async_validate_voice_access",
            return_value=(True, "ok"),
        ),
    ):
        result = await hass_ready.config_entries.flow.async_init(
            DOMAIN,
            context={
                "source": SOURCE_REAUTH,
                "entry_id": entry.entry_id,
                "unique_id": entry.unique_id,
            },
            data=entry.data,
        )
        result = await hass_ready.config_entries.flow.async_configure(
            result["flow_id"], {CONF_API_KEY: "sk-taken"}
        )

    assert result["type"] == FlowResultType.ABORT
    assert result["reason"] == "already_configured"
    assert entry.data[CONF_API_KEY] == "sk-old"
    assert entry.unique_id == api_key_unique_id("sk-old")
    assert _models_request_count(requests) == 1
    await http_client.aclose()


async def test_setup_auth_failed_starts_reauth_flow(
    hass_ready: HomeAssistant,
) -> None:
    """AC-3: ConfigEntryAuthFailed during setup starts a reauth flow."""
    http_client, requests = _models_transport(status=400, body=XAI_INVALID_KEY_400)
    entry = MockConfigEntry(
        domain=DOMAIN,
        title="xAI Grok",
        data={CONF_API_KEY: "sk-bad"},
        options=dict(RECOMMENDED_PARENT_OPTIONS),
        version=1,
        minor_version=4,
        unique_id=api_key_unique_id("sk-bad"),
        subentries_data=[
            {
                "subentry_type": "conversation",
                "title": "Grok Conversation",
                "data": dict(RECOMMENDED_CONVERSATION_OPTIONS),
                "unique_id": None,
            },
        ],
    )
    entry.add_to_hass(hass_ready)

    with patch(
        "custom_components.grok_conversation.get_async_client",
        return_value=http_client,
    ):
        assert not await hass_ready.config_entries.async_setup(entry.entry_id)
        await hass_ready.async_block_till_done()

    assert entry.state is ConfigEntryState.SETUP_ERROR
    flows = hass_ready.config_entries.flow.async_progress_by_handler(DOMAIN)
    assert any(flow["context"].get("source") == SOURCE_REAUTH for flow in flows)
    assert _models_request_count(requests) == 1
    await http_client.aclose()
