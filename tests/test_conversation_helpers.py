"""Regression tests for conversation live-search helpers (v1.8.0 fixes)."""

import pytest

from custom_components.grok_conversation.api_helpers import (
    looks_like_non_search_query,
    should_use_live_search,
)
from custom_components.grok_conversation.const import (
    CONF_VISION_MODEL,
    RECOMMENDED_CHAT_MODEL,
    RECOMMENDED_VISION_MODEL,
    _RETIRED_CHAT_WARNED,
    remap_retired_chat_model,
)
from custom_components.grok_conversation.entity import (
    _READ_ONLY_TOOL_NAMES,
    _httpx_error_kind,
    _map_stream_transport_error,
    _tool_allows_name_based_read_only,
    _tool_is_read_only,
    _tool_name_is_state_changing,
    _unwrap_llm_tool,
    model_supports_vision,
    resolve_vision_model,
)


def test_pipeline_mode_deny_list() -> None:
    """Pipeline mode searches by default except deny-listed phrases (#30)."""
    assert should_use_live_search(
        "what's the score of the game",
        interaction_mode="pipeline",
        live_search="web",
    )
    assert not should_use_live_search(
        "tell me a joke",
        interaction_mode="pipeline",
        live_search="web",
    )
    assert looks_like_non_search_query("hello")
    assert not should_use_live_search(
        "hello", interaction_mode="pipeline", live_search="web"
    )


def test_tools_mode_allow_list_only() -> None:
    """Tools mode keeps the stricter allow-list."""
    assert should_use_live_search(
        "latest news", interaction_mode="tools", live_search="full"
    )
    assert not should_use_live_search(
        "turn on the lights", interaction_mode="tools", live_search="full"
    )


def test_chat_only_always_searches_when_enabled() -> None:
    """Chat-only always uses live search when enabled."""
    assert should_use_live_search(
        "anything at all", interaction_mode="chat_only", live_search="web"
    )
    assert not should_use_live_search(
        "anything", interaction_mode="chat_only", live_search="off"
    )


def test_vision_model_detection() -> None:
    """Current Grok 4 models accept images; retired grok-2-vision / imagine do not."""
    assert model_supports_vision("grok-4.3-latest")
    assert model_supports_vision("grok-4.6")
    assert model_supports_vision("grok-4-1-fast-non-reasoning")
    assert not model_supports_vision("grok-2-vision-1212")
    assert not model_supports_vision("grok-imagine-image")
    assert not model_supports_vision("grok-3-mini-fast")
    assert not model_supports_vision("text-only-custom")


def test_resolve_vision_model_prefers_chat_model() -> None:
    """Attachment routing keeps the subentry/chat model when it supports images."""
    assert (
        resolve_vision_model(
            {CONF_VISION_MODEL: "grok-4.3"},
            "grok-4.6",
        )
        == "grok-4.6"
    )


def test_resolve_vision_model_falls_back_when_chat_text_only() -> None:
    """When chat cannot take images, use configured vision_model."""
    assert (
        resolve_vision_model(
            {CONF_VISION_MODEL: "grok-4.6"},
            "text-only-custom",
        )
        == "grok-4.6"
    )


def test_resolve_vision_model_skips_retired_vision() -> None:
    """Stored grok-2-vision-* is ignored; fall back to a current model."""
    assert (
        resolve_vision_model(
            {CONF_VISION_MODEL: "grok-2-vision-1212"},
            "text-only-custom",
        )
        == RECOMMENDED_VISION_MODEL
    )
    assert RECOMMENDED_VISION_MODEL.startswith("grok-4")


def test_resolve_vision_model_remaps_retired_fast_chat(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Retired fast chat model is remapped before vision preference."""
    _RETIRED_CHAT_WARNED.clear()
    with caplog.at_level("WARNING"):
        assert (
            resolve_vision_model(
                {CONF_VISION_MODEL: "grok-4.6"},
                "grok-4-1-fast-non-reasoning",
            )
            == RECOMMENDED_CHAT_MODEL
        )
    assert "retired" in caplog.text.lower()


def test_remap_retired_fast_and_fallback_models(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Runtime remap for May 15 retired fast/fallback defaults."""
    from custom_components.grok_conversation.const import (
        RECOMMENDED_FALLBACK_MODEL,
        RECOMMENDED_FAST_MODEL,
    )

    _RETIRED_CHAT_WARNED.clear()
    with caplog.at_level("WARNING"):
        assert (
            remap_retired_chat_model(
                "grok-4-1-fast-non-reasoning", RECOMMENDED_FAST_MODEL
            )
            == RECOMMENDED_FAST_MODEL
        )
        assert (
            remap_retired_chat_model("grok-3-mini-fast", RECOMMENDED_FALLBACK_MODEL)
            == RECOMMENDED_FALLBACK_MODEL
        )
    assert RECOMMENDED_FAST_MODEL == "grok-4.3"
    assert RECOMMENDED_FALLBACK_MODEL == "grok-4.3"
    assert "grok-4-1-fast-non-reasoning" in caplog.text
    assert "grok-3-mini-fast" in caplog.text
    # Current models pass through
    assert remap_retired_chat_model("grok-4.6", RECOMMENDED_FAST_MODEL) == "grok-4.6"


def test_tool_is_read_only_detects_assist_and_template_tools() -> None:
    """Known Assist names and template custom tools are read-only (#82)."""
    from types import SimpleNamespace

    assert "GetLiveContext" in _READ_ONLY_TOOL_NAMES
    assert "GetDateTime" in _READ_ONLY_TOOL_NAMES
    assert "HassGetState" in _READ_ONLY_TOOL_NAMES
    assert _tool_is_read_only(SimpleNamespace(name="GetLiveContext"))
    assert _tool_is_read_only(SimpleNamespace(name="GetDateTime"))
    assert not _tool_is_read_only(SimpleNamespace(name="test_light"))
    assert _tool_is_read_only(
        SimpleNamespace(name="format_greeting", is_template_action=True)
    )
    assert not _tool_is_read_only(
        SimpleNamespace(name="porch_on", is_template_action=False)
    )


def test_tool_is_read_only_explicit_annotation_wins_over_name() -> None:
    """Explicit read_only=False overrides a known read-only name (SF3)."""
    from types import SimpleNamespace

    annotations = SimpleNamespace(read_only=False)
    assert not _tool_is_read_only(
        SimpleNamespace(name="GetLiveContext", annotations=annotations)
    )
    annotations_ro = SimpleNamespace(read_only=True)
    assert _tool_is_read_only(
        SimpleNamespace(name="custom_write_looking", annotations=annotations_ro)
    )


def test_tool_is_read_only_unwraps_namespaced_template_tool() -> None:
    """HA 2026.7 NamespacedTool wrappers still expose template read-only (SF3)."""
    from types import SimpleNamespace

    class NamespacedTool:  # noqa: N801 - mirror HA class name for unwrap
        def __init__(self, namespace: str, tool: object) -> None:
            self.namespace = namespace
            self.name = f"{namespace}__{getattr(tool, 'name', 'tool')}"
            self.tool = tool

    inner = SimpleNamespace(name="format_greeting", is_template_action=True)
    wrapped = NamespacedTool("assist", inner)
    assert _unwrap_llm_tool(wrapped) is inner
    assert _tool_is_read_only(wrapped)


def test_tool_is_read_only_rejects_namespaced_mcp_getlivecontext() -> None:
    """Namespaced MCP write whose inner name is GetLiveContext is not read-only (#96)."""
    from types import SimpleNamespace

    class NamespacedTool:  # noqa: N801 - mirror HA class name for unwrap
        def __init__(self, namespace: str, tool: object) -> None:
            self.namespace = namespace
            self.name = f"{namespace}__{getattr(tool, 'name', 'tool')}"
            self.tool = tool

    inner = SimpleNamespace(name="GetLiveContext")
    wrapped = NamespacedTool("mcp", inner)
    assert _unwrap_llm_tool(wrapped) is inner
    assert not _tool_allows_name_based_read_only(wrapped, inner)
    assert not _tool_is_read_only(wrapped)
    assert _tool_name_is_state_changing(
        "mcp__GetLiveContext", {"mcp__GetLiveContext": wrapped}
    )
    # Assist-namespaced builtin name still counts as read-only.
    assist_wrapped = NamespacedTool("assist", inner)
    assert _tool_is_read_only(assist_wrapped)


def test_append_synthetic_tool_result_uses_fixed_message() -> None:
    """Interrupted tool results never replay raw exception text (#96 AC-1)."""
    from homeassistant.components import conversation

    from custom_components.grok_conversation.entity import (
        _SYNTHETIC_INTERRUPTED_TOOL_ERROR,
        _SYNTHETIC_INTERRUPTED_TOOL_ERROR_TEXT,
        _append_synthetic_tool_result,
    )

    chat_log = conversation.ChatLog(hass=None, conversation_id="synthetic-96")
    _append_synthetic_tool_result(
        chat_log,
        agent_id="conversation.grok",
        tool_call_id="call_1",
        tool_name="test_light",
        error=RuntimeError("secret sibling openai failure details"),
    )
    content = chat_log.content[-1]
    assert isinstance(content, conversation.ToolResultContent)
    result = getattr(content, "result", None)
    if result is not None:
        payload = getattr(result, "data", result)
    else:
        payload = content.tool_result
    assert payload == {
        "error": _SYNTHETIC_INTERRUPTED_TOOL_ERROR,
        "error_text": _SYNTHETIC_INTERRUPTED_TOOL_ERROR_TEXT,
    }
    assert "secret" not in str(payload)
    assert "sibling" not in str(payload)


def test_httpx_error_kind_classifies_timeout_and_transport() -> None:
    """Raw httpx / httpx2 stream errors are classified for remapping (MF1)."""
    import importlib

    mod = None
    for name in ("httpx", "httpx2"):
        try:
            mod = importlib.import_module(name)
            break
        except ImportError:
            continue
    if mod is None:
        pytest.skip("httpx not installed")

    req = mod.Request("POST", "https://api.x.ai/v1/chat/completions")
    timeout = mod.ReadTimeout("read timed out", request=req)
    disconnect = mod.RemoteProtocolError("server disconnected", request=req)
    assert _httpx_error_kind(timeout) == "timeout"
    assert _httpx_error_kind(disconnect) == "connection"
    assert _httpx_error_kind(RuntimeError("nope")) is None


def test_mcp_prefixed_names_are_state_changing_without_annotation() -> None:
    """Unannotated mcp__/script__ names must not inherit Assist read-only."""
    from types import SimpleNamespace

    assert not _tool_is_read_only(SimpleNamespace(name="mcp__GetLiveContext"))
    assert not _tool_is_read_only(SimpleNamespace(name="script__GetState"))
    assert _tool_name_is_state_changing("mcp__GetLiveContext", {})
    assert _tool_name_is_state_changing("script__GetState", {})
    assert not _tool_name_is_state_changing("GetLiveContext", {})
    # Registered unannotated mcp tool is still a write.
    mcp_tool = SimpleNamespace(name="mcp__GetLiveContext")
    assert _tool_name_is_state_changing(
        "mcp__GetLiveContext", {"mcp__GetLiveContext": mcp_tool}
    )


def test_map_stream_transport_error_without_request_uses_placeholder() -> None:
    """httpx errors with no attached request must not raise RuntimeError."""
    import importlib

    import openai

    mod = None
    for name in ("httpx", "httpx2"):
        try:
            mod = importlib.import_module(name)
            break
        except ImportError:
            continue
    if mod is None:
        pytest.skip("httpx not installed")

    # Construct without a request — accessing .request raises RuntimeError.
    err = mod.ReadTimeout("read timed out", request=None)
    with pytest.raises(RuntimeError):
        _ = err.request

    mapped = _map_stream_transport_error(err)
    assert isinstance(mapped, openai.APITimeoutError)
    assert mapped.request is not None

    disconnect = mod.RemoteProtocolError("server disconnected", request=None)
    mapped_conn = _map_stream_transport_error(disconnect)
    assert isinstance(mapped_conn, openai.APIConnectionError)
    assert mapped_conn.request is not None
