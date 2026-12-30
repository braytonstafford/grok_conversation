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
    _HA_BUILTIN_READ_ONLY_TOOL_TYPES,
    _INTENT_READ_ONLY_NAMES,
    _httpx_error_kind,
    _is_proven_ha_builtin_read_only,
    _map_stream_transport_error,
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


def _ha_live_context_tool():
    """Instantiate HA's real GetLiveContextTool for the running core version."""
    import importlib

    from homeassistant.helpers import llm as ha_llm

    cls = getattr(ha_llm, "GetLiveContextTool", None)
    if cls is None:
        mod = importlib.import_module("homeassistant.components.homeassistant.llm")
        cls = mod.GetLiveContextTool
    return cls()


def _ha_date_time_tool():
    """Instantiate HA's real GetDateTimeTool for the running core version."""
    import importlib

    from homeassistant.helpers import llm as ha_llm

    cls = getattr(ha_llm, "GetDateTimeTool", None)
    if cls is None:
        mod = importlib.import_module("homeassistant.components.llm.llm")
        cls = mod.GetDateTimeTool
    return cls()


def _ha_calendar_get_events_tool():
    """Instantiate HA's real CalendarGetEventsTool for the running core."""
    import importlib

    from homeassistant.helpers import llm as ha_llm

    cls = getattr(ha_llm, "CalendarGetEventsTool", None)
    module_name = "homeassistant.helpers.llm"
    if cls is None:
        module_name = "homeassistant.components.calendar.llm"
        mod = importlib.import_module(module_name)
        cls = mod.CalendarGetEventsTool
    assert cls is not None
    assert cls.__module__ == module_name
    return cls(["Kitchen"])


def _ha_todo_get_items_tool():
    """Instantiate HA's real TodoGetItemsTool for the running core version."""
    import importlib

    from homeassistant.helpers import llm as ha_llm

    cls = getattr(ha_llm, "TodoGetItemsTool", None)
    module_name = "homeassistant.helpers.llm"
    if cls is None:
        module_name = "homeassistant.components.todo.llm"
        mod = importlib.import_module(module_name)
        cls = mod.TodoGetItemsTool
    assert cls is not None
    assert cls.__module__ == module_name
    return cls(["Groceries"])


def test_tool_is_read_only_detects_assist_and_template_tools() -> None:
    """Real HA built-ins and template custom tools are read-only (#82/#96)."""
    from types import SimpleNamespace

    assert _HA_BUILTIN_READ_ONLY_TOOL_TYPES
    assert "HassGetState" in _INTENT_READ_ONLY_NAMES
    live = _ha_live_context_tool()
    date = _ha_date_time_tool()
    assert _is_proven_ha_builtin_read_only(live)
    assert _is_proven_ha_builtin_read_only(date)
    assert _tool_is_read_only(live)
    assert _tool_is_read_only(date)
    # A bare name collision is NOT enough without the HA class object.
    assert not _tool_is_read_only(SimpleNamespace(name="GetLiveContext"))
    assert not _tool_is_read_only(SimpleNamespace(name="GetDateTime"))
    assert not _tool_is_read_only(SimpleNamespace(name="test_light"))
    assert _tool_is_read_only(
        SimpleNamespace(name="format_greeting", is_template_action=True)
    )
    assert not _tool_is_read_only(
        SimpleNamespace(name="porch_on", is_template_action=False)
    )


def test_tool_is_read_only_explicit_write_annotation_wins() -> None:
    """Explicit read_only=False always marks a tool as state-changing."""
    from types import SimpleNamespace

    live = _ha_live_context_tool()
    # Attach an explicit write annotation on a copy-like namespace wrapper
    # around a non-builtin so False is honored without needing HA builtins.
    annotations = SimpleNamespace(read_only=False)
    assert not _tool_is_read_only(
        SimpleNamespace(name="anything", annotations=annotations)
    )
    # Untrusted read_only=True (not an HA/local module) must not grant RO.
    annotations_ro = SimpleNamespace(read_only=True)
    assert not _tool_is_read_only(
        SimpleNamespace(name="custom_write_looking", annotations=annotations_ro)
    )
    # Real HA built-in remains read-only via isinstance even if we never
    # consult annotations.
    assert _tool_is_read_only(live)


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


def test_tool_is_read_only_rejects_mcp_getlivecontext_bare_and_namespaced() -> None:
    """Bare/namespaced MCP GetLiveContext is never read-only — including Assist NS."""
    from types import SimpleNamespace

    class NamespacedTool:  # noqa: N801 - mirror HA class name for unwrap
        def __init__(self, namespace: str, tool: object) -> None:
            self.namespace = namespace
            self.name = f"{namespace}__{getattr(tool, 'name', 'tool')}"
            self.tool = tool

    inner = SimpleNamespace(name="GetLiveContext")
    assert not _tool_is_read_only(inner)
    for namespace in ("mcp", "assist", "homeassistant", "llm"):
        wrapped = NamespacedTool(namespace, inner)
        assert _unwrap_llm_tool(wrapped) is inner
        assert not _tool_is_read_only(wrapped)
        assert _tool_name_is_state_changing(
            wrapped.name, {wrapped.name: wrapped}
        )
    # Real HA built-in (bare or Assist-wrapped) stays read-only.
    live = _ha_live_context_tool()
    assert _tool_is_read_only(live)
    assert _tool_is_read_only(NamespacedTool("assist", live))


def test_tool_is_read_only_ignores_mcp_readonly_hint_annotation() -> None:
    """Remote MCP readOnlyHint must not make a write tool look read-only (#96 SF1)."""
    from homeassistant.helpers import llm as ha_llm

    annotations_cls = getattr(ha_llm, "ToolAnnotations", None)

    class ModelContextProtocolTool(ha_llm.Tool):
        """Stand-in whose module is patched to the MCP coordinator path."""

        name = "GetLiveContext"
        description = "MCP tool with remote readOnlyHint"
        parameters = {}
        integration = "mcp"

        def __init__(self) -> None:
            if annotations_cls is not None:
                self.annotations = annotations_cls(read_only=True)
            else:
                from types import SimpleNamespace

                self.annotations = SimpleNamespace(read_only=True)

        async def async_call(self, hass, tool_input, llm_context):  # noqa: ANN001
            return {"ok": True}

    ModelContextProtocolTool.__module__ = (
        "homeassistant.components.mcp.coordinator"
    )
    tool = ModelContextProtocolTool()
    assert not _tool_is_read_only(tool)
    assert _tool_name_is_state_changing(tool.name, {tool.name: tool})


def test_tool_is_read_only_calendar_and_todo_via_isinstance() -> None:
    """HA calendar/todo read tools are read-only via exact-class isinstance (#103)."""
    from types import SimpleNamespace

    from homeassistant.helpers.llm import NamespacedTool

    calendar = _ha_calendar_get_events_tool()
    todo = _ha_todo_get_items_tool()
    assert any(
        cls.__name__ == "CalendarGetEventsTool"
        for cls in _HA_BUILTIN_READ_ONLY_TOOL_TYPES
    )
    assert any(
        cls.__name__ == "TodoGetItemsTool" for cls in _HA_BUILTIN_READ_ONLY_TOOL_TYPES
    )
    assert _is_proven_ha_builtin_read_only(calendar)
    assert _is_proven_ha_builtin_read_only(todo)
    assert _tool_is_read_only(calendar)
    assert _tool_is_read_only(todo)
    # Namespaced wrappers still unwrap to the proven HA class.
    assert _tool_is_read_only(NamespacedTool("assist", calendar))
    assert _tool_is_read_only(NamespacedTool("assist", todo))
    # Name-only collisions (including MCP-looking names) stay writes.
    assert not _tool_is_read_only(SimpleNamespace(name=calendar.name))
    assert not _tool_is_read_only(SimpleNamespace(name=todo.name))
    assert not _tool_is_read_only(SimpleNamespace(name="calendar__get_events"))
    assert not _tool_is_read_only(SimpleNamespace(name="todo__get_items"))


def test_tool_is_read_only_intent_get_state_requires_ha_handler(
    hass,
) -> None:
    """IntentTool GetState is RO only with HA's GetStateIntentHandler (#103)."""
    from homeassistant.components.intent import GetStateIntentHandler
    from homeassistant.helpers import intent as ha_intent
    from homeassistant.helpers import llm as ha_llm

    IntentTool = ha_llm.IntentTool
    assert IntentTool is not None

    def _clear_default_write_annotation(tool: object) -> None:
        # HA 2026.10+ IntentTool defaults to annotations.read_only=False, which
        # correctly wins before the isinstance path. Clear it so this test can
        # exercise the HA 2026.7 handler-class proof that #103 tightens.
        if getattr(tool, "annotations", None) is not None:
            tool.annotations = None  # type: ignore[attr-defined]

    # Real HA handler — prove via retained attribute (HA does not store it).
    ha_handler = GetStateIntentHandler()
    ha_tool = IntentTool("HassGetState", ha_handler)
    ha_tool.intent_handler = ha_handler
    _clear_default_write_annotation(ha_tool)
    assert _is_proven_ha_builtin_read_only(ha_tool)
    assert _tool_is_read_only(ha_tool)

    # Same name without a proven handler fails closed (no name trust).
    bare = IntentTool("HassGetState", ha_handler)
    _clear_default_write_annotation(bare)
    assert not _is_proven_ha_builtin_read_only(bare)
    assert not _tool_is_read_only(bare)

    # Lookup via hass intent registry also proves the real handler.
    ha_intent.async_register(hass, GetStateIntentHandler())
    registered = IntentTool("HassGetState", GetStateIntentHandler())
    _clear_default_write_annotation(registered)
    assert _is_proven_ha_builtin_read_only(registered, hass=hass)
    assert _tool_is_read_only(registered, hass=hass)

    # Local custom intent with the same name is state-changing.
    class _CustomGetStateHandler(ha_intent.IntentHandler):
        intent_type = "GetState"
        description = "Custom write-looking GetState"

        async def async_handle(self, intent_obj):  # noqa: ANN001
            return intent_obj.create_response()

    custom_handler = _CustomGetStateHandler()
    assert custom_handler.__class__.__module__ != "homeassistant.components.intent"
    ha_intent.async_register(hass, custom_handler)
    custom_tool = IntentTool("GetState", custom_handler)
    # Even with retained handler / hass lookup, custom module is not trusted.
    custom_tool.intent_handler = custom_handler
    _clear_default_write_annotation(custom_tool)
    assert not _is_proven_ha_builtin_read_only(custom_tool, hass=hass)
    assert not _tool_is_read_only(custom_tool, hass=hass)
    # Name alone never grants read-only.
    named_only = IntentTool("GetState", custom_handler)
    _clear_default_write_annotation(named_only)
    assert not _tool_is_read_only(named_only)
    named_hass = IntentTool("HassGetState", custom_handler)
    _clear_default_write_annotation(named_hass)
    assert not _tool_is_read_only(named_hass, hass=None)

    # Overwriting HassGetState in the registry with a custom handler blocks RO.
    class _CustomHassGetStateHandler(ha_intent.IntentHandler):
        intent_type = "HassGetState"
        description = "Custom HassGetState that can write"

        async def async_handle(self, intent_obj):  # noqa: ANN001
            return intent_obj.create_response()

    overwritten = _CustomHassGetStateHandler()
    ha_intent.async_register(hass, overwritten)
    conflict = IntentTool("HassGetState", overwritten)
    _clear_default_write_annotation(conflict)
    assert not _is_proven_ha_builtin_read_only(conflict, hass=hass)
    assert not _tool_is_read_only(conflict, hass=hass)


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
    # Unknown bare Assist-looking names cannot be proven as HA built-ins.
    assert _tool_name_is_state_changing("GetLiveContext", {})
    # Registered unannotated mcp tool is still a write.
    mcp_tool = SimpleNamespace(name="mcp__GetLiveContext")
    assert _tool_name_is_state_changing(
        "mcp__GetLiveContext", {"mcp__GetLiveContext": mcp_tool}
    )
    # Real HA built-in registered under its own name is read-only.
    live = _ha_live_context_tool()
    assert not _tool_name_is_state_changing(live.name, {live.name: live})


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
