"""Shared LLM entity base for Grok Conversation and AI Task."""

from __future__ import annotations

from collections.abc import AsyncGenerator, AsyncIterable, Callable
from dataclasses import dataclass, field
import importlib
import inspect
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal

import openai
from openai.types.chat import ChatCompletionMessageParam
from voluptuous_openapi import convert

from homeassistant.components import conversation
from homeassistant.config_entries import ConfigEntry, ConfigSubentry
from homeassistant.const import CONF_LLM_HASS_API
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers import device_registry as dr, llm
from homeassistant.helpers.entity import Entity
from homeassistant.util import dt as dt_util
from homeassistant.util import slugify
from homeassistant.util.json import json_loads

try:
    import probatio
except ImportError:  # pragma: no cover - HA < 2026.8 may lack probatio
    probatio = None  # type: ignore[assignment]

# HA 2026.10+; absent on 2026.7–2026.9 — fall back to plain dict tool results.
ToolResult = getattr(llm, "ToolResult", None)

from .api_helpers import (
    CODE_INTERPRETER_INCLUDE_OUTPUTS,
    async_chat_completion,
    async_chat_completion_stream,
    async_delete_uploaded_files,
    async_responses_create,
    async_upload_file_for_chat,
    build_live_search_tools,
    chat_messages_to_responses_input,
    chat_tool_to_responses_function,
    code_interpreter_tool,
    estimate_code_interpreter_cost_usd,
    extract_code_execution_call_count,
    extract_responses_citations,
    extract_responses_function_calls,
    extract_responses_text,
    extract_server_side_tool_usage,
    extract_usage,
    extract_usage_cost_usd,
    format_citations,
    format_code_interpreter_output_text,
    is_document_attachment_mime,
    normalize_attachment_mime,
    responses_output_to_input_items,
    sniff_pdf_bytes,
)
from .const import (
    CHAT_IMAGE_MAX_BYTES,
    CONF_BUDGET_WARN_USD,
    CONF_CHAT_MODEL,
    CONF_FALLBACK_MODEL,
    CONF_HOME_CONTEXT,
    CONF_INTERACTION_MODE,
    CONF_LOCATION_CONTEXT,
    CONF_MAX_TOKENS,
    CONF_PROMPT,
    CONF_REASONING_EFFORT,
    CONF_SEND_USER_NAME,
    CONF_TEMPERATURE,
    CONF_TOP_P,
    CONF_VISION_MODEL,
    CONF_VOICE_OPTIMIZED,
    DOCUMENT_MAX_BYTES,
    DOCUMENT_MAX_FILES,
    DOCUMENT_MAX_TOTAL_BYTES,
    DOMAIN,
    LIVE_SEARCH_OFF,
    LOGGER,
    MODE_CHAT_ONLY,
    RECOMMENDED_AI_TASK_MAX_TOKENS,
    RECOMMENDED_CHAT_MODEL,
    RECOMMENDED_FALLBACK_MODEL,
    RECOMMENDED_HOME_CONTEXT,
    RECOMMENDED_INTERACTION_MODE,
    RECOMMENDED_LOCATION_CONTEXT,
    RECOMMENDED_SEND_USER_NAME,
    RECOMMENDED_VOICE_OPTIMIZED,
    RECOMMENDED_MAX_TOKENS,
    RECOMMENDED_TEMPERATURE,
    RECOMMENDED_TOP_P,
    RECOMMENDED_VISION_MODEL,
    RETIRED_VISION_MODELS,
    remap_retired_chat_model,
)
from .log_privacy import exception_log_meta, format_ha_error
from .exceptions import TokenLengthExceededError
from .response_memory import (
    ResponseMemoryStore,
    format_volatile_chain_payload,
    is_previous_response_rejected,
    labeled_volatile_section,
    latest_user_responses_input,
    normalize_llm_api_ids,
    render_ha_style_date_time_line,
    responses_memory_fingerprint,
    stable_exposed_entities_signature,
    volatile_context_input_item,
)
from .usage import UsageTracker

# Max number of back and forth with the LLM to generate a response
MAX_TOOL_ITERATIONS = 10

# IntentTool covers many write intents. These names are only a pre-filter;
# trust still requires HA's own GetStateIntentHandler (#103) — never name alone.
_INTENT_READ_ONLY_NAMES = frozenset({"HassGetState", "GetState"})

# Exact module + class for HA's built-in state query intent handler.
_HA_GET_STATE_HANDLER_MODULE = "homeassistant.components.intent"
_HA_GET_STATE_HANDLER_NAME = "GetStateIntentHandler"

# Exact modules whose tool annotations / template flags we trust. Remote MCP
# ``readOnlyHint`` (mapped to annotations.read_only on newer HA) is excluded.
_TRUSTED_LOCAL_TOOL_MODULES = frozenset(
    {
        "homeassistant.helpers.llm",
        "homeassistant.components.homeassistant.llm",
        "homeassistant.components.llm.llm",
        "custom_components.grok_conversation.custom_tools",
    }
)

# Fixed synthetic tool-result text for interrupted calls (#96). Never replay
# raw exception text (or a sibling tool's error) back to the model.
_SYNTHETIC_INTERRUPTED_TOOL_ERROR = "interrupted"
_SYNTHETIC_INTERRUPTED_TOOL_ERROR_TEXT = (
    "This action may already have run. Do not repeat it without checking."
)


def _load_ha_builtin_read_only_tool_types() -> tuple[type, ...]:
    """Import HA's real built-in read-only tool classes from exact modules.

    HA 2026.7 keeps GetLiveContextTool / GetDateTimeTool / IntentTool /
    CalendarGetEventsTool / TodoGetItemsTool on ``homeassistant.helpers.llm``.
    Newer cores move context/date/calendar/todo tools into component modules
    while IntentTool stays on helpers.
    """
    found: list[type] = []
    seen: set[type] = set()

    def _add(cls: Any, expected_module: str) -> None:
        if not isinstance(cls, type):
            return
        if getattr(cls, "__module__", None) != expected_module:
            return
        if cls in seen:
            return
        seen.add(cls)
        found.append(cls)

    for name in (
        "GetLiveContextTool",
        "GetDateTimeTool",
        "IntentTool",
        "CalendarGetEventsTool",
        "TodoGetItemsTool",
    ):
        _add(getattr(llm, name, None), "homeassistant.helpers.llm")

    try:
        ha_llm = importlib.import_module(
            "homeassistant.components.homeassistant.llm"
        )
    except ImportError:
        ha_llm = None
    if ha_llm is not None:
        _add(
            getattr(ha_llm, "GetLiveContextTool", None),
            "homeassistant.components.homeassistant.llm",
        )

    try:
        llm_llm = importlib.import_module("homeassistant.components.llm.llm")
    except ImportError:
        llm_llm = None
    if llm_llm is not None:
        _add(
            getattr(llm_llm, "GetDateTimeTool", None),
            "homeassistant.components.llm.llm",
        )

    try:
        calendar_llm = importlib.import_module(
            "homeassistant.components.calendar.llm"
        )
    except ImportError:
        calendar_llm = None
    if calendar_llm is not None:
        _add(
            getattr(calendar_llm, "CalendarGetEventsTool", None),
            "homeassistant.components.calendar.llm",
        )

    try:
        todo_llm = importlib.import_module("homeassistant.components.todo.llm")
    except ImportError:
        todo_llm = None
    if todo_llm is not None:
        _add(
            getattr(todo_llm, "TodoGetItemsTool", None),
            "homeassistant.components.todo.llm",
        )

    return tuple(found)


def _load_ha_get_state_handler_types() -> tuple[type, ...]:
    """Import HA's GetStateIntentHandler from its exact module."""
    try:
        intent_comp = importlib.import_module("homeassistant.components.intent")
    except ImportError:
        return ()
    cls = getattr(intent_comp, _HA_GET_STATE_HANDLER_NAME, None)
    if not isinstance(cls, type):
        return ()
    if getattr(cls, "__module__", None) != _HA_GET_STATE_HANDLER_MODULE:
        return ()
    return (cls,)


_HA_BUILTIN_READ_ONLY_TOOL_TYPES = _load_ha_builtin_read_only_tool_types()
_HA_GET_STATE_HANDLER_TYPES = _load_ha_get_state_handler_types()

# Back-compat alias used by older unit tests / imports.
_READ_ONLY_TOOL_NAMES = _INTENT_READ_ONLY_NAMES | frozenset(
    {"GetLiveContext", "GetDateTime"}
)


def _is_namespaced_tool(tool: Any) -> bool:
    """True when ``tool`` is HA's NamespacedTool wrapper."""
    return type(tool).__name__ == "NamespacedTool" or (
        hasattr(tool, "namespace") and hasattr(tool, "tool")
    )


def _unwrap_llm_tool(tool: Any) -> Any:
    """Unwrap HA ``NamespacedTool`` wrappers to the underlying tool."""
    seen: set[int] = set()
    current = tool
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        inner = getattr(current, "tool", None)
        if inner is None or inner is current:
            break
        # NamespacedTool exposes ``namespace`` + ``tool``; don't unwrap
        # unrelated objects that happen to have a ``tool`` attribute.
        if _is_namespaced_tool(current):
            current = inner
            continue
        break
    return current


def _tool_origin_module(tool: Any) -> str:
    """Return the defining module of ``tool``'s concrete class."""
    return getattr(type(tool), "__module__", "") or ""


def _annotations_are_locally_trusted(unwrapped: Any) -> bool:
    """True when annotations come from HA core or this integration — not MCP."""
    return _tool_origin_module(unwrapped) in _TRUSTED_LOCAL_TOOL_MODULES


def _handler_is_ha_get_state(handler: Any) -> bool:
    """True when ``handler`` is HA's own GetStateIntentHandler (class/module)."""
    if handler is None:
        return False
    for cls in _HA_GET_STATE_HANDLER_TYPES:
        if isinstance(handler, cls):
            return True
    htype = type(handler)
    return (
        getattr(htype, "__module__", None) == _HA_GET_STATE_HANDLER_MODULE
        and htype.__name__ == _HA_GET_STATE_HANDLER_NAME
    )


def _resolve_intent_handler_for_tool(
    unwrapped: Any, hass: Any | None
) -> Any | None:
    """Return the intent handler backing an IntentTool, if it can be proven.

    HA's IntentTool does not retain the handler instance. Prefer an explicit
    ``intent_handler`` attribute when present (tests / future HA); otherwise
    look up the registered handler for the tool's intent type via ``hass``.
    """
    for attr in ("intent_handler", "_intent_handler"):
        handler = getattr(unwrapped, attr, None)
        if handler is not None:
            return handler
    if hass is None:
        return None
    intent_type = getattr(unwrapped, "intent_type", None) or getattr(
        unwrapped, "name", None
    )
    if not isinstance(intent_type, str) or not intent_type:
        return None
    try:
        from homeassistant.helpers import intent as ha_intent

        handlers = ha_intent.async_get(hass)
    except Exception:  # noqa: BLE001 — fail closed when intent registry unavailable
        return None
    for handler in handlers:
        if getattr(handler, "intent_type", None) == intent_type:
            return handler
    return None


def _intent_tool_is_ha_get_state_read_only(
    unwrapped: Any, hass: Any | None
) -> bool:
    """True only when IntentTool is proven to dispatch HA's GetState handler.

    Never trusts tool name or NamespacedTool namespace alone (#103). A local
    custom intent registered as ``HassGetState`` / ``GetState`` stays
    state-changing.
    """
    name = getattr(unwrapped, "name", None) or ""
    intent_type = getattr(unwrapped, "intent_type", None) or name
    if (
        name not in _INTENT_READ_ONLY_NAMES
        and intent_type not in _INTENT_READ_ONLY_NAMES
    ):
        return False
    handler = _resolve_intent_handler_for_tool(unwrapped, hass)
    return _handler_is_ha_get_state(handler)


def _is_proven_ha_builtin_read_only(
    unwrapped: Any, hass: Any | None = None
) -> bool:
    """True only for isinstance against HA's own built-in read-only tools.

    Never trusts tool names or NamespacedTool namespaces — an MCP write named
    ``GetLiveContext`` (bare or wrapped, including colliding Assist / LLM
    namespaces) must stay state-changing (#96 MF1/MF2). IntentTool named
    ``HassGetState``/``GetState`` additionally requires HA's own
    GetStateIntentHandler (#103).
    """
    for cls in _HA_BUILTIN_READ_ONLY_TOOL_TYPES:
        if not isinstance(unwrapped, cls):
            continue
        # IntentTool also backs write intents (HassTurnOn, …).
        if cls.__name__ == "IntentTool":
            return _intent_tool_is_ha_get_state_read_only(unwrapped, hass)
        return True
    return False


def _chat_log_has_datetime_tool(chat_log: conversation.ChatLog) -> bool:
    """True when Assist exposes GetDateTime (including ``llm__GetDateTime``).

    Matches HA's check: ``tool.name.endswith("GetDateTime")`` on the name
    visible to HA, and also on the unwrapped tool name.
    """
    llm_api = getattr(chat_log, "llm_api", None)
    if llm_api is None:
        return False
    for tool in getattr(llm_api, "tools", None) or ():
        for candidate in (
            getattr(tool, "name", None),
            getattr(_unwrap_llm_tool(tool), "name", None),
        ):
            if isinstance(candidate, str) and candidate.endswith("GetDateTime"):
                return True
    return False


def _resolve_get_exposed_entities() -> Any | None:
    """Locate HA's Assist exposure helper across core versions.

    * HA ≤2026.11: ``homeassistant.helpers.llm._get_exposed_entities``
    * HA 2026.12+: ``homeassistant.components.homeassistant.llm.async_get_exposed_entities``
      (``@callback`` sync function despite the ``async_`` prefix)
    """
    get_exposed = getattr(llm, "_get_exposed_entities", None)
    if get_exposed is not None:
        return get_exposed
    try:
        ha_llm = importlib.import_module(
            "homeassistant.components.homeassistant.llm"
        )
    except ImportError:
        return None
    return getattr(ha_llm, "async_get_exposed_entities", None) or getattr(
        ha_llm, "_get_exposed_entities", None
    )


_EXPOSURE_FP_UNAVAILABLE_LOGGED = False


def _log_exposure_fingerprint_unavailable(reason: str) -> None:
    """Log once at DEBUG when Assist exposure cannot be fingerprinted safely."""
    global _EXPOSURE_FP_UNAVAILABLE_LOGGED
    if _EXPOSURE_FP_UNAVAILABLE_LOGGED:
        return
    _EXPOSURE_FP_UNAVAILABLE_LOGGED = True
    LOGGER.debug(
        "Assist exposure fingerprint unavailable (%s); "
        "response memory will not chain until exposure can be read",
        reason,
    )


def _assist_exposed_entities_signature(
    hass: Any, assistant: str | None
) -> tuple[list[dict[str, str]], bool]:
    """Sorted Assist exposure signature (ids + names, no live states).

    Returns ``(signature, ok)``. When ``ok`` is False the caller must not
    chain (full-history turn) — the helper is missing, returned an unexpected
    shape/coroutine, or raised. No Assist API (``assistant`` is None) is
    treated as OK with an empty signature.
    """
    if not assistant:
        return [], True
    get_exposed = _resolve_get_exposed_entities()
    if get_exposed is None:
        _log_exposure_fingerprint_unavailable("exposure helper not found")
        return [], False
    try:
        exposed = get_exposed(hass, assistant, include_state=False)
        if inspect.iscoroutine(exposed):
            exposed.close()
            _log_exposure_fingerprint_unavailable(
                "exposure helper returned a coroutine"
            )
            return [], False
        if inspect.isawaitable(exposed):
            _log_exposure_fingerprint_unavailable(
                "exposure helper returned an awaitable"
            )
            return [], False
        if not isinstance(exposed, dict):
            _log_exposure_fingerprint_unavailable(
                f"unexpected exposure type {type(exposed).__name__}"
            )
            return [], False
        return stable_exposed_entities_signature(exposed), True
    except Exception:  # noqa: BLE001 — fingerprint must not break the turn
        _log_exposure_fingerprint_unavailable("exposure helper raised or bad shape")
        LOGGER.debug("Assist exposure fingerprint error detail", exc_info=True)
        return [], False


def _memory_assistant_id(chat_log: conversation.ChatLog) -> str | None:
    """Assistant id used for Assist exposure (always ``conversation`` in HA).

    Prefer ``llm_context.assistant`` when present. On some HA versions the
    merged/namespaced API instance may omit it even though Assist tools are
    attached — fall back to ``conversation.DOMAIN`` whenever an llm_api is set.
    """
    llm_api = getattr(chat_log, "llm_api", None)
    if llm_api is None:
        return None
    llm_context = getattr(llm_api, "llm_context", None)
    assistant = getattr(llm_context, "assistant", None)
    if assistant:
        return str(assistant)
    return getattr(conversation, "DOMAIN", "conversation")


def _responses_memory_fingerprint_from_options(
    *,
    model: str | None,
    tools: list[dict[str, Any]] | None,
    options: dict[str, Any],
    exposed_entities: list[dict[str, str]] | None = None,
    extra_system_prompt: str | None = None,
) -> str:
    """Fingerprint raw subentry options + Assist exposure + caller extras."""
    mode = options.get(CONF_INTERACTION_MODE, RECOMMENDED_INTERACTION_MODE)
    if mode == MODE_CHAT_ONLY:
        api_ids: list[str] = []
        exposure: list[dict[str, str]] = []
    else:
        api_ids = normalize_llm_api_ids(options.get(CONF_LLM_HASS_API))
        exposure = list(exposed_entities or [])
    return responses_memory_fingerprint(
        model=model,
        configured_prompt=options.get(CONF_PROMPT),
        tools=tools,
        home_context_enabled=bool(
            options.get(CONF_HOME_CONTEXT, RECOMMENDED_HOME_CONTEXT)
        ),
        llm_api_ids=api_ids,
        interaction_mode=mode,
        location_context=options.get(
            CONF_LOCATION_CONTEXT, RECOMMENDED_LOCATION_CONTEXT
        ),
        voice_optimized=options.get(
            CONF_VOICE_OPTIMIZED, RECOMMENDED_VOICE_OPTIMIZED
        ),
        send_user_name=options.get(
            CONF_SEND_USER_NAME, RECOMMENDED_SEND_USER_NAME
        ),
        exposed_entities=exposure,
        extra_system_prompt=extra_system_prompt or "",
    )


def _tool_is_read_only(tool: Any, hass: Any | None = None) -> bool:
    """Return True when a tool is proven not to change device state.

    Proven read-only sources (#96/#103):
    * ``annotations.read_only=False`` always wins (explicit write).
    * ``annotations.read_only=True`` only when the unwrapped tool is defined
      by HA core or this integration — never remote MCP ``readOnlyHint``.
    * Custom YAML template tools (``is_template_action``).
    * ``isinstance`` against HA's own GetLiveContextTool / GetDateTimeTool /
      CalendarGetEventsTool / TodoGetItemsTool / IntentTool classes imported
      from their exact modules. IntentTool additionally requires HA's own
      GetStateIntentHandler (never name/namespace alone).

    Anything else — including bare or namespaced MCP tools whose name is
    ``GetLiveContext``, or MCP servers titled Assist/HomeAssistant/LLM — is
    state-changing.
    """
    unwrapped = _unwrap_llm_tool(tool)
    # Prefer wrapper annotations (newer HA copies them) then the inner tool
    # (HA 2026.7 NamespacedTool does not copy annotations).
    for candidate in (tool, unwrapped):
        annotations = getattr(candidate, "annotations", None)
        if annotations is None:
            continue
        read_only = getattr(annotations, "read_only", None)
        if read_only is False:
            return False
        if read_only is True and _annotations_are_locally_trusted(unwrapped):
            return True
        # Untrusted read_only=True (e.g. MCP readOnlyHint): ignore and continue.
    if getattr(unwrapped, "is_template_action", False):
        return True
    return _is_proven_ha_builtin_read_only(unwrapped, hass=hass)


def _tool_name_is_state_changing(
    tool_name: str,
    tools_by_name: dict[str, Any],
    hass: Any | None = None,
) -> bool:
    """True when ``tool_name`` is not known to be read-only."""
    if not tool_name:
        return True
    tool = tools_by_name.get(tool_name)
    if tool is not None:
        return not _tool_is_read_only(tool, hass=hass)
    # Unknown names cannot be proven as HA built-ins — treat as writes.
    return True


def _chat_log_tools_by_name(chat_log: conversation.ChatLog) -> dict[str, Any]:
    """Map tool names (including NamespacedTool + unwrapped) to tools."""
    tools_by_name: dict[str, Any] = {}
    llm_api = getattr(chat_log, "llm_api", None)
    if llm_api is None:
        return tools_by_name
    for tool in getattr(llm_api, "tools", None) or ():
        name = getattr(tool, "name", None)
        if isinstance(name, str) and name:
            tools_by_name[name] = tool
        unwrapped = _unwrap_llm_tool(tool)
        uname = getattr(unwrapped, "name", None)
        if isinstance(uname, str) and uname and uname not in tools_by_name:
            tools_by_name[uname] = tool
    return tools_by_name


def _chat_log_ran_state_changing_tool(
    chat_log: conversation.ChatLog, checkpoint: int
) -> bool:
    """True if a non-read-only tool was dispatched after ``checkpoint``.

    Inspects both ``ToolResultContent`` and non-external
    ``AssistantContent.tool_calls``. The latter covers tools that acted and
    then raised before HA recorded a result (e.g. a bare ``OpenAIError``),
    and parallel batches where a later sibling fails after a write.
    """
    tools_by_name = _chat_log_tools_by_name(chat_log)
    hass = getattr(chat_log, "hass", None)

    for content in chat_log.content[checkpoint:]:
        if isinstance(content, conversation.ToolResultContent):
            tool_name = getattr(content, "tool_name", None) or ""
            if _tool_name_is_state_changing(tool_name, tools_by_name, hass=hass):
                return True
            continue
        if not isinstance(content, conversation.AssistantContent):
            continue
        for tool_call in getattr(content, "tool_calls", None) or ():
            if getattr(tool_call, "external", False):
                continue
            tool_name = (
                getattr(tool_call, "tool_name", None)
                or getattr(tool_call, "name", None)
                or ""
            )
            if _tool_name_is_state_changing(
                str(tool_name), tools_by_name, hass=hass
            ):
                return True
    return False


def _append_synthetic_tool_result(
    chat_log: conversation.ChatLog,
    *,
    agent_id: str,
    tool_call_id: str,
    tool_name: str,
    error: BaseException | None = None,
) -> None:
    """Append a synthetic error tool result compatible with HA 2026.7+.

    Uses a fixed generic payload so the next model turn never sees raw
    exception text, and parallel siblings never inherit each other's error
    (#96 AC-1). The original exception stays in the logs only.
    """
    if error is not None:
        LOGGER.debug(
            "Synthetic tool result for %s (%s): %s",
            tool_name,
            type(error).__name__,
            error,
        )
    payload: dict[str, Any] = {
        "error": _SYNTHETIC_INTERRUPTED_TOOL_ERROR,
        "error_text": _SYNTHETIC_INTERRUPTED_TOOL_ERROR_TEXT,
    }
    fields = getattr(conversation.ToolResultContent, "__dataclass_fields__", {})
    kwargs: dict[str, Any] = {
        "agent_id": agent_id,
        "tool_call_id": tool_call_id,
        "tool_name": tool_name,
    }
    if "result" in fields and ToolResult is not None:
        kwargs["result"] = ToolResult(data=payload, error=True)
    else:
        kwargs["tool_result"] = payload
    chat_log.content.append(conversation.ToolResultContent(**kwargs))


def _ensure_tool_results_for_retained_history(
    chat_log: conversation.ChatLog,
    checkpoint: int,
    *,
    agent_id: str,
    error: BaseException,
) -> None:
    """Fill missing tool results so retained history is API-replayable.

    A tool that raises after dispatch can leave ``AssistantContent.tool_calls``
    without a matching ``ToolResultContent``. The next Assist turn would
    replay that unpaired call and xAI/OpenAI would reject it.
    """
    answered: set[str] = set()
    for content in chat_log.content[checkpoint:]:
        if isinstance(content, conversation.ToolResultContent):
            call_id = getattr(content, "tool_call_id", None) or ""
            if call_id:
                answered.add(call_id)

    for content in chat_log.content[checkpoint:]:
        if not isinstance(content, conversation.AssistantContent):
            continue
        content_agent = getattr(content, "agent_id", None) or agent_id
        for tool_call in getattr(content, "tool_calls", None) or ():
            call_id = getattr(tool_call, "id", None) or ""
            if not call_id or call_id in answered:
                continue
            tool_name = (
                getattr(tool_call, "tool_name", None)
                or getattr(tool_call, "name", None)
                or "unknown"
            )
            _append_synthetic_tool_result(
                chat_log,
                agent_id=content_agent,
                tool_call_id=call_id,
                tool_name=str(tool_name),
                error=error,
            )
            answered.add(call_id)


def _httpx_error_kind(err: BaseException) -> Literal["timeout", "connection"] | None:
    """Classify raw httpx / httpx2 transport errors from stream iteration."""
    for cls in type(err).mro():
        module = getattr(cls, "__module__", "") or ""
        if "httpx" not in module:
            continue
        name = cls.__name__
        if name in (
            "TimeoutException",
            "ReadTimeout",
            "WriteTimeout",
            "ConnectTimeout",
            "PoolTimeout",
        ):
            return "timeout"
        if name in (
            "RemoteProtocolError",
            "LocalProtocolError",
            "ConnectError",
            "ReadError",
            "WriteError",
            "NetworkError",
            "ProtocolError",
            "ProxyError",
            "UnsupportedProtocol",
            "TransportError",
        ):
            return "connection"
    return None


def _synthetic_httpx_request() -> Any:
    """Build a minimal httpx/httpx2 Request for mapped OpenAI errors."""
    for mod_name in ("httpx2", "httpx"):
        try:
            mod = importlib.import_module(mod_name)
            return mod.Request("POST", "https://api.x.ai/v1/chat/completions")
        except Exception:  # noqa: BLE001
            continue
    return SimpleNamespace(
        method="POST",
        url="https://api.x.ai/v1/chat/completions",
    )


def _request_from_transport_error(err: BaseException) -> Any:
    """Return the httpx request on ``err``, or a synthetic placeholder.

    httpx/httpx2 ``.request`` is a property that raises ``RuntimeError`` when
    no request was attached — ``getattr(..., None)`` still invokes it.
    """
    try:
        request = err.request  # type: ignore[attr-defined]
    except (AttributeError, RuntimeError):
        request = None
    if request is not None:
        return request
    return _synthetic_httpx_request()


def _map_stream_transport_error(err: BaseException) -> openai.OpenAIError | None:
    """Map a raw httpx transport error to an OpenAI API connection/timeout."""
    kind = _httpx_error_kind(err)
    if kind is None:
        return None
    request = _request_from_transport_error(err)
    if kind == "timeout":
        return openai.APITimeoutError(request=request)
    return openai.APIConnectionError(
        message=str(err) or "Connection error.",
        request=request,
    )


async def map_upstream_stream_transport_errors(
    stream: AsyncIterable[Any],
) -> AsyncGenerator[Any, None]:
    """Yield upstream chunks; remap httpx transport errors to OpenAI errors.

    The OpenAI SDK maps transport failures while *sending* a request, but
    while *reading* a stream raw ``httpx`` / ``httpx2`` errors escape. Remap
    those so Assist streaming still uses the fallback model path (AC-1).

    Scoped to the upstream Chat Completions stream only — HA tool exceptions
    must not be reclassified as xAI failures.
    """
    try:
        async for chunk in stream:
            yield chunk
    except openai.OpenAIError:
        raise
    except Exception as err:
        mapped = _map_stream_transport_error(err)
        if mapped is not None:
            raise mapped from err
        raise


@dataclass
class PreparedAttachments:
    """Attachments prepared for Chat Completions and/or Responses."""

    parts: list[dict[str, Any]]
    has_images: bool = False
    has_documents: bool = False
    uploaded_file_ids: list[str] = field(default_factory=list)


@dataclass
class ChatCompletionStreamState:
    """Mutable result collected while consuming a Chat Completions stream."""

    finish_reason: str | None = None
    usage: Any = None
    # Raw OpenAI-style tool calls (id / function.name / function.arguments)
    # captured for working_messages when convert_content_to_param would
    # re-serialize ToolInput args (parse-error paths need the original JSON).
    raw_tool_calls: list[Any] = field(default_factory=list)


def _delta_attr(obj: Any, *names: str) -> Any:
    """Read an attribute or mapping key from an SDK object / dict / mock."""
    for name in names:
        if obj is None:
            return None
        if isinstance(obj, dict):
            if name in obj:
                return obj[name]
            continue
        val = getattr(obj, name, None)
        if val is not None:
            return val
    return None


async def _async_close_stream(stream: Any) -> None:
    """Close a Chat Completions stream if the object exposes ``close()``.

    The OpenAI SDK's ``AsyncStream`` only auto-closes when the body is read
    to completion; mid-stream errors and early cancel leave the HTTP
    connection open until GC unless we close explicitly. Mock/async-gen
    streams without ``close`` are a no-op.
    """
    close = getattr(stream, "close", None)
    if close is None or not callable(close):
        return
    result = close()
    if inspect.isawaitable(result):
        await result


async def transform_chat_completion_stream(
    stream: AsyncIterable[Any],
    *,
    parse_tool_calls: Callable[
        [Any], tuple[list[llm.ToolInput], dict[str, dict[str, Any]]]
    ],
    state: ChatCompletionStreamState,
) -> AsyncGenerator[
    conversation.AssistantContentDeltaDict
    | dict[str, Any]
]:
    """Transform Chat Completions chunks into HA chat-log deltas.

    Content tokens are yielded as they arrive. Tool-call argument fragments
    are accumulated until the stream ends, then emitted as complete
    ``ToolInput`` values (matching core openai_conversation / ollama).

    Malformed tool-argument JSON is marked ``external=True`` so HA does not
    execute the tool; a synthetic ``tool_result`` delta carries the parse
    error back to the model (same behavior as the non-streaming path).
    """
    role_sent = False
    # index → {id, name, arguments}
    pending: dict[int, dict[str, str]] = {}

    async for chunk in stream:
        usage = _delta_attr(chunk, "usage")
        if usage is not None:
            state.usage = usage

        choices = _delta_attr(chunk, "choices") or ()
        if not choices:
            continue

        choice = choices[0]
        finish = _delta_attr(choice, "finish_reason")
        if finish:
            state.finish_reason = finish

        delta = _delta_attr(choice, "delta")
        if delta is None:
            continue

        if not role_sent:
            yield {"role": "assistant"}
            role_sent = True

        content = _delta_attr(delta, "content")
        if content:
            yield {"content": content}

        tool_deltas = _delta_attr(delta, "tool_calls") or ()
        for tc_delta in tool_deltas:
            idx_raw = _delta_attr(tc_delta, "index")
            idx = int(idx_raw) if idx_raw is not None else len(pending)
            entry = pending.setdefault(
                idx, {"id": "", "name": "", "arguments": ""}
            )
            tc_id = _delta_attr(tc_delta, "id")
            if tc_id:
                entry["id"] = str(tc_id)
            fn = _delta_attr(tc_delta, "function")
            if fn is not None:
                name = _delta_attr(fn, "name")
                if name:
                    entry["name"] = str(name)
                args_part = _delta_attr(fn, "arguments")
                if args_part:
                    entry["arguments"] += str(args_part)

    if not pending:
        return

    raw_calls: list[Any] = []
    for idx in sorted(pending):
        entry = pending[idx]
        call_id = entry["id"] or f"call_{idx}"
        raw_calls.append(
            SimpleNamespace(
                id=call_id,
                type="function",
                function=SimpleNamespace(
                    name=entry["name"] or "",
                    arguments=entry["arguments"] or "{}",
                ),
            )
        )
    state.raw_tool_calls = raw_calls

    ha_calls, parse_errors = parse_tool_calls(raw_calls)
    for call in ha_calls:
        if call.id in parse_errors:
            call.external = True
    if ha_calls:
        yield {"tool_calls": ha_calls}

    for call_id, payload in parse_errors.items():
        call = next((c for c in ha_calls if c.id == call_id), None)
        tool_name = call.tool_name if call is not None else "unknown"
        if ToolResult is not None:
            yield {
                "role": "tool_result",
                "tool_call_id": call_id,
                "tool_name": tool_name,
                "result": ToolResult(data=payload, error=True),
            }
        else:
            # HA 2026.7–2026.9: tool_result key with a plain dict.
            yield {
                "role": "tool_result",
                "tool_call_id": call_id,
                "tool_name": tool_name,
                "tool_result": payload,
            }


def _strip_json_from_response(response: str) -> str:
    """Strip JSON objects from the end of LLM responses."""
    if not response:
        return response
    last_brace_index = response.rfind("{")
    if last_brace_index == -1:
        return response
    potential_json = response[last_brace_index:]
    try:
        json.loads(potential_json)
        return response[:last_brace_index].strip()
    except json.JSONDecodeError:
        return response


def sanitize_tool_schema(schema: Any) -> dict[str, Any]:
    """Normalize tool JSON schema for xAI function calling.

    xAI rejects roots that are anyOf/oneOf unions (e.g. HA HassStartTimer).
    Merge properties from every object branch so alternate arg shapes
    (name vs hours/minutes/seconds) are all still available to the model.
    """
    if not isinstance(schema, dict):
        return {
            "type": "object",
            "properties": {},
            "additionalProperties": True,
        }

    def _merge_union_branches(branches: list[Any]) -> dict[str, Any] | None:
        """Collapse anyOf/oneOf/allOf into one object schema."""
        props: dict[str, Any] = {}
        objectish = 0
        for branch in branches:
            if not isinstance(branch, dict):
                continue
            branch = _clean(branch)
            if not isinstance(branch, dict):
                continue
            if branch.get("type") == "object" or "properties" in branch:
                objectish += 1
                nested = branch.get("properties")
                if isinstance(nested, dict):
                    props.update(nested)
        if objectish:
            return {
                "type": "object",
                "properties": props,
                "additionalProperties": True,
            }
        for branch in branches:
            if isinstance(branch, dict):
                return _clean(branch)
        return None

    def _clean(node: Any) -> Any:
        if not isinstance(node, dict):
            return node
        node = dict(node)

        for union_key in ("anyOf", "oneOf", "allOf"):
            if union_key not in node or not isinstance(node[union_key], list):
                continue
            branches = node[union_key]
            merged = _merge_union_branches(branches)
            rest = {
                k: v
                for k, v in node.items()
                if k not in (union_key, "required")
            }
            if isinstance(merged, dict):
                node = {**rest, **merged}
            else:
                node = rest
            break

        t = node.get("type")
        if isinstance(t, list):
            if "object" in t:
                node["type"] = "object"
            elif "array" in t:
                node["type"] = "array"
            elif t:
                node["type"] = t[0]

        if "properties" in node and isinstance(node["properties"], dict):
            node["properties"] = {
                key: _clean(value) for key, value in node["properties"].items()
            }
        if "items" in node:
            node["items"] = _clean(node["items"])
        if "additionalProperties" in node and isinstance(
            node["additionalProperties"], dict
        ):
            node["additionalProperties"] = _clean(node["additionalProperties"])

        node.pop("not", None)
        return node

    cleaned = _clean(schema)

    if not isinstance(cleaned, dict):
        cleaned = {}
    if cleaned.get("type") != "object" and "properties" not in cleaned:
        cleaned = {
            "type": "object",
            "properties": {"value": cleaned} if cleaned else {},
            "additionalProperties": True,
        }
    cleaned.setdefault("type", "object")
    if cleaned["type"] != "object":
        cleaned = {
            "type": "object",
            "properties": {"value": cleaned},
            "additionalProperties": True,
        }
    cleaned.setdefault("properties", {})
    if not isinstance(cleaned["properties"], dict):
        cleaned["properties"] = {}

    for bad in ("oneOf", "anyOf", "allOf", "not", "enum"):
        cleaned.pop(bad, None)
    if "required" in cleaned and not cleaned.get("properties"):
        cleaned.pop("required", None)

    return cleaned


# Backwards-compatible alias used by conversation imports during refactor
_sanitize_tool_schema = sanitize_tool_schema


def format_tool(
    tool: llm.Tool, custom_serializer: Callable[[Any], Any] | None
) -> dict[str, Any]:
    """Format tool specification for xAI / OpenAI-compatible function calling."""
    # Custom YAML tools already store a JSON Schema object — skip openapi convert.
    raw_schema = getattr(tool, "parameters_json_schema", None)
    if isinstance(raw_schema, dict):
        schema = sanitize_tool_schema(raw_schema)
        return {
            "type": "function",
            "function": {
                "name": tool.name,
                "description": tool.description or "",
                "parameters": schema,
            },
        }

    serializer = custom_serializer or llm.selector_serializer
    try:
        if probatio is not None:
            raw_schema = probatio.to_openapi(
                tool.parameters,
                custom_serializer=serializer,
                openapi_version="3.1.0",
            )
        else:
            raw_schema = convert(tool.parameters, custom_serializer=serializer)
    except Exception as err:  # noqa: BLE001
        LOGGER.warning(
            "Failed to convert schema for tool %s (%s); using empty object schema",
            tool.name,
            exception_log_meta(err),
        )
        LOGGER.debug(
            "Failed to convert schema for tool %s detail: %s",
            tool.name,
            err,
        )
        raw_schema = {"type": "object", "properties": {}}

    schema = sanitize_tool_schema(raw_schema)
    return {
        "type": "function",
        "function": {
            "name": tool.name,
            "description": tool.description or "",
            "parameters": schema,
        },
    }


def _adjust_strict_schema(schema: dict[str, Any]) -> None:
    """Make a JSON schema valid for strict structured outputs.

    xAI / OpenAI strict mode requires every property to appear in ``required``.
    Optional fields are made nullable (``[type, "null"]``) and then required,
    matching core ``openai_conversation`` behavior.
    """
    node_type = schema.get("type")
    if node_type == "object" or "properties" in schema:
        schema.setdefault("additionalProperties", False)
        props = schema.get("properties")
        if not isinstance(props, dict):
            return
        required = list(schema.get("required") or [])
        for prop, prop_info in props.items():
            if isinstance(prop_info, dict):
                _adjust_strict_schema(prop_info)
            if prop not in required:
                if isinstance(prop_info, dict):
                    ptype = prop_info.get("type")
                    if isinstance(ptype, list):
                        if "null" not in ptype:
                            prop_info["type"] = [*ptype, "null"]
                    elif ptype is not None:
                        prop_info["type"] = [ptype, "null"]
                    else:
                        prop_info["type"] = ["string", "null"]
                required.append(prop)
        schema["required"] = required
    elif node_type == "array" and isinstance(schema.get("items"), dict):
        _adjust_strict_schema(schema["items"])


def format_structured_output(
    structure: Any, llm_api: llm.APIInstance | None
) -> dict[str, Any]:
    """Convert a structure schema for xAI json_schema response_format.

    HA 2026.7 used voluptuous (+ voluptuous_openapi). HA 2026.8+ uses
    probatio.Schema. Support both so we stay compatible with the declared
    min version and current core.
    """
    serializer = (
        llm_api.custom_serializer if llm_api else llm.selector_serializer
    )
    raw_schema: Any
    if probatio is not None and isinstance(structure, probatio.Schema):
        raw_schema = probatio.to_openapi(
            structure,
            custom_serializer=serializer,
            openapi_version="3.1.0",
        )
    else:
        raw_schema = convert(structure, custom_serializer=serializer)

    if not isinstance(raw_schema, dict):
        raise HomeAssistantError(
            f"Could not convert structure schema to JSON Schema: {raw_schema!r}"
        )

    schema = sanitize_tool_schema(raw_schema)
    # Structured outputs default additionalProperties to false on xAI
    schema["additionalProperties"] = False

    def _force_no_additional(node: Any) -> None:
        if not isinstance(node, dict):
            return
        if node.get("type") == "object" or "properties" in node:
            node["additionalProperties"] = False
        props = node.get("properties")
        if isinstance(props, dict):
            for child in props.values():
                _force_no_additional(child)
        if "items" in node:
            _force_no_additional(node["items"])

    _force_no_additional(schema)
    _adjust_strict_schema(schema)
    return schema


def _tool_result_payload(tool_result: Any) -> str:
    """Serialize tool results for the model.

    HA 2026.10+ yields ``llm.ToolResult`` (``data`` / ``error``). Older
    HA versions pass a plain JSON object.
    """
    if ToolResult is not None and isinstance(tool_result, ToolResult):
        payload: dict[str, Any] = {"data": tool_result.data}
        if tool_result.error:
            payload["error"] = True
        try:
            return json.dumps(payload, default=str)
        except TypeError:
            return json.dumps({"result": str(tool_result.data)})
    if hasattr(tool_result, "data") and not isinstance(tool_result, dict):
        payload = {
            "data": tool_result.data,
            "error": getattr(tool_result, "error", False),
        }
        try:
            return json.dumps(payload, default=str)
        except TypeError:
            return json.dumps({"result": str(tool_result)})
    try:
        return json.dumps(tool_result, default=str)
    except TypeError:
        return json.dumps({"result": str(tool_result)})


def convert_content_to_param(
    content: conversation.Content,
) -> list[ChatCompletionMessageParam]:
    """Convert any native chat message for this agent to the native format."""
    messages: list[ChatCompletionMessageParam] = []

    if isinstance(content, conversation.ToolResultContent):
        # Prefer ``result`` (ToolResult); ``tool_result`` is deprecated in HA 2026.10+.
        result = getattr(content, "result", None)
        if result is None:
            result = getattr(content, "tool_result", None)
        tool_message = {
            "role": "tool",
            "content": _tool_result_payload(result),
            "tool_call_id": content.tool_call_id,
        }
        messages.append(tool_message)  # type: ignore[arg-type]
        return messages

    if isinstance(content, conversation.AssistantContent) and content.tool_calls:
        tool_calls_list = []
        for tool_call in content.tool_calls:
            if hasattr(tool_call, "function"):
                tool_calls_list.append(
                    {
                        "id": tool_call.id,
                        "type": "function",
                        "function": {
                            "name": tool_call.function.name,
                            "arguments": tool_call.function.arguments,
                        },
                    }
                )
            elif hasattr(tool_call, "tool_name"):
                args = getattr(tool_call, "tool_args", {})
                tool_calls_list.append(
                    {
                        "id": tool_call.id
                        if hasattr(tool_call, "id")
                        else str(hash(tool_call)),
                        "type": "function",
                        "function": {
                            "name": tool_call.tool_name,
                            "arguments": json.dumps(args)
                            if not isinstance(args, str)
                            else args,
                        },
                    }
                )
            elif isinstance(tool_call, dict):
                tool_calls_list.append(
                    {
                        "id": tool_call.get("id", ""),
                        "type": "function",
                        "function": {
                            "name": tool_call.get(
                                "tool_name", tool_call.get("name", "")
                            ),
                            "arguments": json.dumps(
                                tool_call.get(
                                    "tool_args", tool_call.get("arguments", {})
                                )
                            ),
                        },
                    }
                )
            else:
                tool_calls_list.append(
                    {
                        "id": getattr(tool_call, "id", ""),
                        "type": "function",
                        "function": {
                            "name": getattr(
                                tool_call,
                                "tool_name",
                                getattr(tool_call, "name", ""),
                            ),
                            "arguments": json.dumps(
                                getattr(
                                    tool_call,
                                    "tool_args",
                                    getattr(tool_call, "arguments", {}),
                                )
                            ),
                        },
                    }
                )

        messages.append(
            {
                "role": "assistant",
                "content": content.content or "",
                "tool_calls": tool_calls_list,
            }
        )  # type: ignore[arg-type]
        return messages

    if isinstance(content, conversation.UserContent):
        role: Literal["user", "assistant", "system", "developer"] = content.role
        text = content.content or ""
        attachments = getattr(content, "attachments", None) or ()
        if attachments:
            # Multimodal parts are attached later in _async_handle_chat_log
            # once files are read off the event loop. Here keep text only;
            # attachment expansion happens when building the request.
            messages.append({"role": role, "content": text})
        elif text:
            messages.append({"role": role, "content": text})
        return messages

    if hasattr(content, "content") and content.content:
        role = content.role
        if role == "developer":
            role = "system"
        messages.append({"role": role, "content": content.content})
    return messages


def model_supports_vision(model: str) -> bool:
    """Return True if the model accepts image input.

    Current Grok 4.x chat models accept images. Retired ``grok-2-vision-*``
    ids are not usable. Image-generation / voice / embedding models do not
    accept chat image input.
    """
    mid = (model or "").strip().lower()
    if not mid:
        return False
    if any(
        marker in mid
        for marker in ("imagine", "tts", "stt", "voice", "embedding", "embed")
    ):
        return False
    # Retired dedicated vision models (xAI removed grok-2-vision-*)
    if mid.startswith("grok-2-vision") or mid.startswith("grok-2-image"):
        return False
    if "vision" in mid:
        return True
    # Grok 4+ chat models accept image input per xAI docs (2026)
    if mid.startswith("grok-4") or mid.startswith("grok-build"):
        return True
    if mid in {"grok-3", "grok-3-mini", "grok-3-mini-fast", "grok-3-fast"}:
        # Grok 3 family: text-only unless vision variant
        return False
    # Default chat model aliases (latest) track current multimodal Grok
    if mid in {"grok-4.3-latest", "grok-4-latest", "grok-4.5-latest", "grok-4.6-latest"}:
        return True
    return mid.startswith("grok-4")


def resolve_vision_model(options: dict[str, Any], chat_model: str) -> str:
    """Pick a vision-capable model for attachment requests.

    Prefer the configured chat model when it accepts images so AI Task
    subentries (and Assist) keep the user's chosen model/cost. Only fall
    back to ``vision_model`` / ``RECOMMENDED_VISION_MODEL`` when the chat
    model cannot take images. Retired ``grok-2-vision-*`` values are skipped.
    """
    chat = remap_retired_chat_model(chat_model, RECOMMENDED_CHAT_MODEL)
    if model_supports_vision(chat):
        return chat
    configured = options.get(CONF_VISION_MODEL)
    if configured and configured not in RETIRED_VISION_MODELS:
        configured = remap_retired_chat_model(str(configured), RECOMMENDED_VISION_MODEL)
        if model_supports_vision(str(configured)):
            return str(configured)
    return RECOMMENDED_VISION_MODEL


class GrokBaseLLMEntity(Entity):
    """Shared Grok LLM helpers for conversation and AI Task entities."""

    _attr_has_entity_name = True
    _attr_name: str | None = None

    def __init__(
        self,
        entry: ConfigEntry,
        subentry: ConfigSubentry | None = None,
    ) -> None:
        """Initialize the base entity."""
        self.entry = entry
        self.subentry = subentry
        if subentry is not None:
            # Use the device name only (has_entity_name). Setting both the
            # entity name and device name to the subentry title produced
            # ai_task.grok_ai_task_grok_ai_task / "Grok AI Task Grok AI Task".
            self._attr_name = None
            self._attr_unique_id = subentry.subentry_id
            self._attr_device_info = dr.DeviceInfo(
                identifiers={(DOMAIN, subentry.subentry_id)},
                name=subentry.title,
                manufacturer="xAI",
                model="Grok",
                entry_type=dr.DeviceEntryType.SERVICE,
            )

    def _llm_options(self) -> dict[str, Any]:
        """Return options for this entity (subentry data or entry options)."""
        if self.subentry is not None:
            return dict(self.subentry.data)
        return dict(self.entry.options)

    def _usage_tracker(self) -> UsageTracker | None:
        data = self.hass.data.get(DOMAIN, {}).get(self.entry.entry_id)
        if not data:
            return None
        return data.get("usage")

    def _response_memory_store(self) -> ResponseMemoryStore | None:
        data = self.hass.data.get(DOMAIN, {}).get(self.entry.entry_id)
        if not data:
            return None
        store = data.get("response_memory")
        return store if isinstance(store, ResponseMemoryStore) else None

    def _response_memory_subentry_id(self) -> str | None:
        if self.subentry is not None:
            return str(self.subentry.subentry_id)
        return None

    async def _record_usage(
        self,
        model: str,
        prompt_tokens: int,
        completion_tokens: int,
        *,
        service: str,
        cached_tokens: int = 0,
        extra_cost_usd: float = 0.0,
        input_price_per_m: float | None = None,
        output_price_per_m: float | None = None,
    ) -> None:
        tracker = self._usage_tracker()
        if tracker:
            kwargs: dict[str, Any] = {
                "model": model,
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "cached_tokens": cached_tokens,
                "service": service,
                "extra_cost_usd": extra_cost_usd,
            }
            if input_price_per_m is not None:
                kwargs["input_price_per_m"] = input_price_per_m
            if output_price_per_m is not None:
                kwargs["output_price_per_m"] = output_price_per_m
            await tracker.async_record(**kwargs)
            budget = float(
                self.entry.options.get(CONF_BUDGET_WARN_USD, 0) or 0
            )
            if budget > 0 and tracker.snapshot.estimated_cost_usd >= budget:
                LOGGER.warning(
                    "Grok estimated spend $%.4f exceeded budget warn $%.2f",
                    tracker.snapshot.estimated_cost_usd,
                    budget,
                )
                self.hass.bus.async_fire(
                    f"{DOMAIN}_budget_warning",
                    {
                        "entry_id": self.entry.entry_id,
                        "estimated_cost_usd": tracker.snapshot.estimated_cost_usd,
                        "budget_warn_usd": budget,
                    },
                )

    async def _async_prepare_attachments(
        self,
        attachments: list[Any],
        client: Any,
    ) -> PreparedAttachments:
        """Prepare image + document attachments for the LLM.

        Images stay as Chat Completions ``image_url`` data URIs (also remapped
        to ``input_image`` on the Responses path). Documents are uploaded to
        the xAI Files API and attached as Responses ``input_file`` + ``file_id``
        (xAI does not accept inline PDF bytes on chat).
        """
        from . import encode_file

        if not attachments:
            return PreparedAttachments(parts=[])

        # Reject excess documents before any Files API upload.
        doc_candidates = 0
        for attachment in attachments:
            mime = normalize_attachment_mime(getattr(attachment, "mime_type", None))
            path_raw = getattr(attachment, "path", None)
            path = Path(path_raw) if path_raw is not None else None
            if mime.startswith("image/"):
                continue
            if is_document_attachment_mime(mime, path):
                doc_candidates += 1
        if doc_candidates > DOCUMENT_MAX_FILES:
            raise HomeAssistantError(
                f"At most {DOCUMENT_MAX_FILES} document attachments "
                "are supported per turn"
            )

        parts: list[dict[str, Any]] = []
        has_images = False
        has_documents = False
        doc_total = 0
        uploaded_file_ids: list[str] = []

        try:
            for attachment in attachments:
                mime = normalize_attachment_mime(
                    getattr(attachment, "mime_type", None)
                )
                path_raw = getattr(attachment, "path", None)
                if path_raw is None:
                    raise HomeAssistantError("Attachment path is missing")
                path = Path(path_raw)
                name = path.name

                if mime.startswith("image/") or (
                    not mime
                    and path.suffix.lower()
                    in {".jpg", ".jpeg", ".png", ".webp", ".gif"}
                ):

                    def _read_image(
                        p: Path = path, declared: str = mime
                    ) -> dict[str, Any]:
                        if not p.exists():
                            raise HomeAssistantError(f"`{p}` does not exist")
                        size = p.stat().st_size
                        if size == 0:
                            raise HomeAssistantError(f"Image `{p.name}` is empty")
                        if size > CHAT_IMAGE_MAX_BYTES:
                            raise HomeAssistantError(
                                f"Image `{p.name}` is {size} bytes; limit is "
                                f"{CHAT_IMAGE_MAX_BYTES} bytes (25 MB)"
                            )
                        encoded_mime, b64 = encode_file(str(p))
                        use_mime = declared or encoded_mime
                        if not str(use_mime).startswith("image/"):
                            raise HomeAssistantError(
                                f"Attachment `{p.name}` is not an image "
                                f"(got {use_mime or 'unknown'})"
                            )
                        return {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:{use_mime};base64,{b64}",
                                "detail": "auto",
                            },
                        }

                    parts.append(
                        await self.hass.async_add_executor_job(_read_image)
                    )
                    has_images = True
                    continue

                if is_document_attachment_mime(mime, path):

                    def _stat_doc(p: Path = path) -> int:
                        if not p.exists():
                            raise HomeAssistantError(f"`{p}` does not exist")
                        size = p.stat().st_size
                        if size == 0:
                            raise HomeAssistantError(
                                f"Document `{p.name}` is empty"
                            )
                        if size > DOCUMENT_MAX_BYTES:
                            raise HomeAssistantError(
                                f"Document `{p.name}` is {size} bytes; "
                                f"limit is {DOCUMENT_MAX_BYTES} bytes (50 MB)"
                            )
                        return size

                    size = await self.hass.async_add_executor_job(_stat_doc)
                    doc_total += size
                    if doc_total > DOCUMENT_MAX_TOTAL_BYTES:
                        raise HomeAssistantError(
                            "Document attachments total "
                            f"{doc_total} bytes; limit is "
                            f"{DOCUMENT_MAX_TOTAL_BYTES} bytes (100 MB)"
                        )

                    # PDF magic-byte check when declared as PDF (or .pdf).
                    if mime == "application/pdf" or path.suffix.lower() == ".pdf":

                        def _check_pdf(p: Path = path) -> None:
                            with p.open("rb") as handle:
                                header = handle.read(8)
                            if not sniff_pdf_bytes(header):
                                raise HomeAssistantError(
                                    f"Document `{p.name}` is not a valid PDF "
                                    "(missing %PDF header)"
                                )

                        await self.hass.async_add_executor_job(_check_pdf)

                    file_id = await async_upload_file_for_chat(
                        client,
                        path,
                        filename=name,
                        max_bytes=DOCUMENT_MAX_BYTES,
                    )
                    uploaded_file_ids.append(file_id)
                    parts.append({"type": "input_file", "file_id": file_id})
                    has_documents = True
                    continue

                raise HomeAssistantError(
                    "Only images and documents (PDF, text, code, CSV, JSON, …) "
                    f"are supported by the xAI API; `{name}` "
                    f"({mime or 'unknown type'}) is not supported"
                )
        except Exception:
            # Earlier uploads in this turn must not linger on partial failure.
            await async_delete_uploaded_files(client, uploaded_file_ids)
            raise

        return PreparedAttachments(
            parts=parts,
            has_images=has_images,
            has_documents=has_documents,
            uploaded_file_ids=uploaded_file_ids,
        )

    def _messages_from_chat_log(
        self,
        chat_log: conversation.ChatLog,
        *,
        attachment_parts: list[dict[str, Any]] | None = None,
    ) -> list[dict[str, Any]]:
        """Build OpenAI-compatible messages from the chat log."""
        messages: list[dict[str, Any]] = []
        last_user_idx: int | None = None
        for content in chat_log.content:
            converted = convert_content_to_param(content)
            if not converted:
                continue
            start = len(messages)
            messages.extend(converted)  # type: ignore[arg-type]
            if isinstance(content, conversation.UserContent):
                last_user_idx = start

        if attachment_parts and last_user_idx is not None:
            msg = messages[last_user_idx]
            text = msg.get("content") or ""
            if isinstance(text, str):
                content_parts: list[dict[str, Any]] = [
                    {"type": "text", "text": text}
                ]
            elif isinstance(text, list):
                content_parts = list(text)
            else:
                content_parts = [{"type": "text", "text": str(text)}]
            content_parts.extend(attachment_parts)
            messages[last_user_idx] = {
                **msg,
                "content": content_parts,
            }
        return messages

    def _openai_tool_calls_to_ha(
        self, tool_calls: Any
    ) -> tuple[list[llm.ToolInput], dict[str, dict[str, Any]]]:
        """Convert OpenAI SDK tool calls to HA ToolInputs.

        Returns ``(tool_inputs, parse_errors)`` where ``parse_errors`` maps
        tool_call id → error payload for malformed argument JSON. Those
        calls must not execute the tool; feed the error back to the model.
        """
        ha_calls: list[llm.ToolInput] = []
        parse_errors: dict[str, dict[str, Any]] = {}
        for tc in tool_calls:
            raw_args = tc.function.arguments or "{}"
            try:
                args = json.loads(raw_args)
            except json.JSONDecodeError as err:
                parse_errors[tc.id] = {
                    "error": f"Invalid tool arguments JSON: {err}",
                    "raw_arguments": raw_args,
                }
                args = {}
            if not isinstance(args, dict):
                parse_errors[tc.id] = {
                    "error": "Invalid tool arguments JSON: expected object",
                    "raw_arguments": raw_args,
                }
                args = {}
            ha_calls.append(
                llm.ToolInput(
                    tool_name=tc.function.name,
                    tool_args=args,
                    id=tc.id,
                )
            )
        return ha_calls, parse_errors

    async def _async_handle_chat_log(
        self,
        chat_log: conversation.ChatLog,
        *,
        structure: Any | None = None,
        structure_name: str | None = None,
        max_iterations: int = MAX_TOOL_ITERATIONS,
        model: str | None = None,
        options: dict[str, Any] | None = None,
        messages: list[dict[str, Any]] | None = None,
        agent_id: str | None = None,
        service: str = "conversation",
        fallback_model: str | None = None,
        inline_live_search: str | None = None,
        show_citations: bool = False,
        search_filters: dict[str, Any] | None = None,
        code_interpreter: bool = False,
        response_memory: bool = False,
        memory_volatile_payload: str | None = None,
        memory_presearch_brief: str | None = None,
        memory_api_prompt: str | None = None,
        memory_extra_system_prompt: str | None = None,
        memory_rendered_user_prompt: str | None = None,
    ) -> None:
        """Run chat completions + tool loop. Does not depend on ConversationInput.

        When ``inline_live_search`` is a non-off Live Search mode and/or
        ``code_interpreter`` / ``response_memory`` is enabled, runs a Responses
        API loop with server tools (``web_search`` / ``x_search`` /
        ``code_interpreter``) alongside HA function tools. Otherwise uses Chat
        Completions.

        Memory kwargs (``memory_*``) are first-class values from the
        conversation entity — never inferred by stripping rendered system
        text — and are delivered as a system input item on chained turns.
        """
        opts = options if options is not None else self._llm_options()
        active_model = remap_retired_chat_model(
            model or opts.get(CONF_CHAT_MODEL),
            RECOMMENDED_CHAT_MODEL,
        )
        agent = agent_id or self.entity_id
        client = self.entry.runtime_data

        attachment_parts: list[dict[str, Any]] | None = None
        has_documents = False
        uploaded_file_ids: list[str] = []
        last_content = chat_log.content[-1] if chat_log.content else None
        if (
            isinstance(last_content, conversation.UserContent)
            and last_content.attachments
        ):
            prepared = await self._async_prepare_attachments(
                list(last_content.attachments),
                client,
            )
            attachment_parts = prepared.parts or None
            has_documents = prepared.has_documents
            uploaded_file_ids = list(prepared.uploaded_file_ids)
            # Images need a vision-capable model; document-only turns keep
            # the configured chat model (agentic file search).
            if prepared.has_images:
                active_model = resolve_vision_model(opts, active_model)

        # Uploaded Files API ids are deleted after the Responses turn (success
        # or error). expires_after on upload remains a backstop.
        try:
            response_format: dict[str, Any] | None = None
            responses_text: dict[str, Any] | None = None
            if structure is not None:
                name = slugify(structure_name or "response")
                schema = format_structured_output(structure, chat_log.llm_api)
                response_format = {
                    "type": "json_schema",
                    "json_schema": {
                        "name": name,
                        "schema": schema,
                        "strict": True,
                    },
                }
                # Responses API uses text.format instead of response_format.
                responses_text = {
                    "format": {
                        "type": "json_schema",
                        "name": name,
                        "schema": schema,
                        "strict": True,
                    }
                }

            use_inline = bool(
                inline_live_search
                and str(inline_live_search).strip().lower()
                not in ("", LIVE_SEARCH_OFF)
            )
            use_code_interpreter = bool(code_interpreter)
            use_response_memory = bool(response_memory)
            # Documents require Responses (input_file + file_id). Images alone
            # stay on Chat Completions. Structured output without documents
            # also stays on Chat Completions. code_interpreter and
            # response_memory are Responses-only.
            use_responses = (
                use_inline
                or has_documents
                or use_code_interpreter
                or use_response_memory
            )
            if use_responses and response_format is not None and not has_documents:
                use_responses = False

            models_to_try = [active_model]
            raw_fb = (
                fallback_model
                if fallback_model is not None
                else opts.get(CONF_FALLBACK_MODEL, RECOMMENDED_FALLBACK_MODEL)
            )
            fb = (
                remap_retired_chat_model(str(raw_fb), RECOMMENDED_FALLBACK_MODEL)
                if raw_fb
                else ""
            )
            # AI Task may omit fallback; conversation keeps entry fallback
            if fb and fb != active_model and service == "conversation":
                models_to_try.append(str(fb))

            last_error: Exception | None = None
            blocked_after_actions = False
            for try_model in models_to_try:
                # Fresh message copy + chat_log checkpoint so a failed primary
                # attempt does not leak partial tool turns into the fallback.
                attempt_messages = (
                    [dict(m) for m in messages] if messages is not None else None
                )
                content_checkpoint = len(chat_log.content)
                try:
                    if use_responses:
                        await self._async_responses_inline_search_loop(
                            chat_log=chat_log,
                            messages=attempt_messages,
                            model=try_model,
                            options=opts,
                            client=client,
                            agent_id=agent,
                            service=service,
                            live_search=(
                                str(inline_live_search)
                                if use_inline
                                else LIVE_SEARCH_OFF
                            ),
                            show_citations=show_citations,
                            search_filters=search_filters or {},
                            attachment_parts=attachment_parts,
                            max_iterations=max_iterations,
                            text=responses_text if has_documents else None,
                            skip_json_strip=structure is not None,
                            code_interpreter=use_code_interpreter,
                            response_memory=use_response_memory,
                            memory_volatile_payload=memory_volatile_payload,
                            memory_presearch_brief=memory_presearch_brief,
                            memory_api_prompt=memory_api_prompt,
                            memory_extra_system_prompt=memory_extra_system_prompt,
                            memory_rendered_user_prompt=memory_rendered_user_prompt,
                        )
                    else:
                        await self._async_tool_loop(
                            chat_log=chat_log,
                            messages=attempt_messages,
                            model=try_model,
                            options=opts,
                            client=client,
                            agent_id=agent,
                            service=service,
                            response_format=response_format,
                            attachment_parts=attachment_parts,
                            max_iterations=max_iterations,
                            skip_json_strip=structure is not None,
                        )
                    return
                except openai.RateLimitError as err:
                    last_error = err
                    LOGGER.error(
                        "Rate limited by xAI on %s: %s",
                        try_model,
                        exception_log_meta(err),
                    )
                    LOGGER.debug(
                        "Rate limited by xAI on %s detail: %s", try_model, err
                    )
                    del chat_log.content[content_checkpoint:]
                    break
                except openai.OpenAIError as err:
                    last_error = err
                    # Device actions are not undone when we roll back the chat
                    # log (#82). If a state-changing tool already ran, stop
                    # rather than letting the fallback repeat it. Read-only
                    # tools do not block the fallback.
                    ran_state_changing = _chat_log_ran_state_changing_tool(
                        chat_log, content_checkpoint
                    )
                    if ran_state_changing:
                        blocked_after_actions = True
                        # Keep tool history so the user can see what already
                        # ran before retrying (SF2). Pair any dispatched
                        # calls that lack a result so the next turn is
                        # API-replayable.
                        _ensure_tool_results_for_retained_history(
                            chat_log,
                            content_checkpoint,
                            agent_id=agent,
                            error=err,
                        )
                        LOGGER.warning(
                            "Model %s failed after a state-changing tool "
                            "(%s); not trying fallback to avoid repeating "
                            "device actions",
                            try_model,
                            exception_log_meta(err),
                        )
                        LOGGER.debug(
                            "Model %s failed after state-changing tool detail: %s",
                            try_model,
                            err,
                        )
                        break
                    del chat_log.content[content_checkpoint:]
                    LOGGER.warning(
                        "Model %s failed (%s); trying fallback if available",
                        try_model,
                        exception_log_meta(err),
                    )
                    LOGGER.debug(
                        "Model %s failed detail: %s", try_model, err
                    )
                    continue
                except TokenLengthExceededError:
                    raise
                except HomeAssistantError:
                    raise
                # Local programming errors must not fall through to the
                # fallback model (AC-4 / #82).

            if isinstance(last_error, openai.RateLimitError):
                raise HomeAssistantError(
                    "Rate limited or insufficient funds"
                ) from last_error
            if blocked_after_actions:
                LOGGER.debug(
                    "Error talking to xAI after device actions detail: %s",
                    last_error,
                    exc_info=True,
                )
                raise HomeAssistantError(
                    format_ha_error(
                        "Error talking to xAI after one or more device actions "
                        "may already have run — check those devices before retrying",
                        last_error,
                    )
                ) from last_error
            LOGGER.debug(
                "Error talking to xAI detail: %s", last_error, exc_info=True
            )
            raise HomeAssistantError(
                format_ha_error("Error talking to xAI", last_error)
            ) from last_error
        finally:
            await async_delete_uploaded_files(client, uploaded_file_ids)

    async def _async_deliver_assistant_text(
        self,
        chat_log: conversation.ChatLog,
        agent_id: str,
        text: str,
    ) -> None:
        """Add final assistant text, preferring the Assist delta stream.

        Inline Live Search uses non-streaming ``responses.create`` (server
        tools + function calls). Delivering the finished answer through
        ``async_add_delta_content_stream`` keeps Assist from sitting blank
        until a single bulk ``async_add_assistant_content`` lands.
        """
        if not text:
            return
        if hasattr(chat_log, "async_add_delta_content_stream"):

            async def _delta_chunks() -> AsyncGenerator[
                conversation.AssistantContentDeltaDict, None
            ]:
                yield {"role": "assistant"}
                # Chunk so the delta listener can paint progressively.
                size = 48
                for i in range(0, len(text), size):
                    yield {"content": text[i : i + size]}

            async for _ in chat_log.async_add_delta_content_stream(
                agent_id, _delta_chunks()
            ):
                pass
            return
        async for _ in chat_log.async_add_assistant_content(
            conversation.AssistantContent(agent_id=agent_id, content=text)
        ):
            pass

    async def _async_responses_inline_search_loop(
        self,
        *,
        chat_log: conversation.ChatLog,
        messages: list[dict[str, Any]] | None,
        model: str,
        options: dict[str, Any],
        client: Any,
        agent_id: str,
        service: str,
        live_search: str,
        show_citations: bool,
        search_filters: dict[str, Any],
        attachment_parts: list[dict[str, Any]] | None,
        max_iterations: int,
        text: dict[str, Any] | None = None,
        skip_json_strip: bool = False,
        code_interpreter: bool = False,
        response_memory: bool = False,
        memory_volatile_payload: str | None = None,
        memory_presearch_brief: str | None = None,
        memory_api_prompt: str | None = None,
        memory_extra_system_prompt: str | None = None,
        memory_rendered_user_prompt: str | None = None,
    ) -> None:
        """Responses loop with server tools + HA function tools.

        Server-side ``web_search`` / ``x_search`` / ``code_interpreter`` run
        inside xAI. Client-side ``function_call`` items execute through the HA
        LLM API, then continue via ``previous_response_id`` +
        ``function_call_output``.

        Also used for document attachments (``input_file`` + ``file_id``) when
        Live Search is off — xAI file chat is Responses-only.

        When ``response_memory`` is on, successful responses are stored with
        ``store=true`` and the id is remembered per HA ``conversation_id`` so
        follow-up turns send ``previous_response_id`` plus only the new input.
        Chained turns deliver fresh rendered prompt / HA API prompt / caller
        extra / home context / pre-search brief as a system input item; xAI
        retains those inputs server-side (they accumulate — prefer the latest).
        The fingerprint uses raw config + Assist exposure ids/names (not
        states) + the caller extra prompt — never live rendered instructions.

        Final assistant text is delivered via the Assist delta stream so the
        UI is not blank while waiting for a bulk content write. If the
        iteration cap is hit, the best text gathered so far is returned
        (matching the Chat Completions loop) instead of raising.
        """
        default_max_tokens = (
            RECOMMENDED_AI_TASK_MAX_TOKENS
            if service == "ai_task"
            else RECOMMENDED_MAX_TOKENS
        )
        # Keep the structured-output text.format payload separate from the
        # model's reply string. The loop used to rebind ``text`` to the reply
        # (#83), so follow-up rounds after a tool call either omitted the
        # schema (empty reply) or sent a plain string as ``text``.
        text_format = text
        working_messages = messages
        if working_messages is None:
            request_messages = self._messages_from_chat_log(
                chat_log, attachment_parts=attachment_parts
            )
        else:
            request_messages = list(working_messages)
            if attachment_parts:
                for i in range(len(request_messages) - 1, -1, -1):
                    if request_messages[i].get("role") == "user":
                        content = request_messages[i].get("content")
                        if isinstance(content, str):
                            request_messages[i] = {
                                **request_messages[i],
                                "content": [
                                    {"type": "text", "text": content},
                                    *attachment_parts,
                                ],
                            }
                        elif isinstance(content, list):
                            request_messages[i] = {
                                **request_messages[i],
                                "content": [*content, *attachment_parts],
                            }
                        break

        search_tools = build_live_search_tools(live_search, **search_filters)
        server_tools = list(search_tools)
        include: list[str] | None = None
        if code_interpreter:
            server_tools.append(code_interpreter_tool())
            include = [CODE_INTERPRETER_INCLUDE_OUTPUTS]
        ha_tools: list[dict[str, Any]] = []
        if chat_log.llm_api:
            for tool in chat_log.llm_api.tools:
                try:
                    ha_tools.append(
                        chat_tool_to_responses_function(
                            format_tool(tool, chat_log.llm_api.custom_serializer)
                        )
                    )
                except Exception as err:  # noqa: BLE001
                    LOGGER.warning(
                        "Skipping tool %s due to schema error: %s",
                        getattr(tool, "name", "?"),
                        exception_log_meta(err),
                    )
                    LOGGER.debug(
                        "Skipping tool %s schema error detail: %s",
                        getattr(tool, "name", "?"),
                        err,
                    )
        tools = [*server_tools, *ha_tools] or None

        full_input_items, full_instructions = chat_messages_to_responses_input(
            request_messages
        )
        input_items: list[dict[str, Any]] = list(full_input_items)
        instructions = full_instructions
        # Base history for id-less replay; grows with server-side output items.
        replay_base: list[dict[str, Any]] = list(input_items)
        previous_response_id: str | None = None
        last_text: str | None = None
        use_memory = bool(response_memory)
        memory_store = self._response_memory_store() if use_memory else None
        memory_subentry = self._response_memory_subentry_id()
        # Fingerprint raw config + Assist exposure ids/names (not states) +
        # caller extra_system_prompt. Never hash rendered instructions or
        # live entity state (#85). When exposure cannot be read reliably,
        # refuse to chain (full-history turn) rather than silently continue.
        exposure_ok = True
        exposed_sig: list[dict[str, str]] = []
        if use_memory:
            exposed_sig, exposure_ok = _assist_exposed_entities_signature(
                self.hass, _memory_assistant_id(chat_log)
            )
        memory_fp = (
            _responses_memory_fingerprint_from_options(
                model=model,
                tools=tools,
                options=options,
                exposed_entities=exposed_sig,
                extra_system_prompt=memory_extra_system_prompt,
            )
            if use_memory
            else ""
        )
        # Document turns upload Files API ids that cleanup deletes after the
        # turn — do not store a chainable id (and drop any prior id).
        turn_had_documents = bool(attachment_parts) and any(
            isinstance(p, dict) and p.get("type") == "input_file"
            for p in (attachment_parts or [])
        )
        # Unreliable exposure: never leave/reuse a chainable id.
        memory_chainable = bool(exposure_ok) and not turn_had_documents
        chained_from_memory = False
        if (
            use_memory
            and memory_store is not None
            and chat_log.conversation_id
        ):
            if not memory_chainable:
                memory_store.clear(
                    chat_log.conversation_id, subentry_id=memory_subentry
                )
            else:
                stored_id = memory_store.get(
                    chat_log.conversation_id,
                    memory_fp,
                    subentry_id=memory_subentry,
                )
                if stored_id:
                    previous_response_id = stored_id
                    # xAI rejects instructions together with previous_response_id
                    # (docs.grok.com / Responses). Deliver fresh rendered prompt,
                    # HA API prompt, caller extras, and volatile home/time as a
                    # system input item. These accumulate in xAI's server-side
                    # history — the model should prefer the latest values (#85).
                    api_prompt = memory_api_prompt
                    if api_prompt is None and getattr(chat_log, "llm_api", None):
                        api_prompt = getattr(chat_log.llm_api, "api_prompt", None)
                    volatile_parts: list[str | None] = [
                        labeled_volatile_section(
                            "Updated rendered user prompt "
                            "(supersedes any earlier rendered prompt):",
                            memory_rendered_user_prompt,
                        ),
                        labeled_volatile_section(
                            "Updated Home Assistant API prompt "
                            "(exposed devices/areas; supersedes any earlier "
                            "API prompt):",
                            api_prompt,
                        ),
                        labeled_volatile_section(
                            "Updated extra system prompt "
                            "(supersedes any earlier extra system prompt):",
                            memory_extra_system_prompt,
                        ),
                        memory_volatile_payload,
                        memory_presearch_brief,
                    ]
                    # HA injects DATE_TIME_PROMPT when GetDateTime is absent
                    # (including namespaced llm__GetDateTime).
                    if not _chat_log_has_datetime_tool(chat_log):
                        volatile_parts.append(
                            render_ha_style_date_time_line(dt_util.now())
                        )
                    volatile_payload = format_volatile_chain_payload(
                        volatile_parts
                    )
                    input_items = latest_user_responses_input(full_input_items)
                    if volatile_payload:
                        input_items = [
                            volatile_context_input_item(volatile_payload),
                            *input_items,
                        ]
                    instructions = None
                    replay_base = list(input_items)
                    chained_from_memory = True

        async def _create_responses_once() -> Any:
            """One responses.create; shared by the loop and the memory retry."""
            use_tools = tools
            # Always resend text.format on every round when structured output
            # was requested — including post-tool follow-ups (#83).
            use_text = text_format
            if (
                text_format is not None
                and chat_log.content
                and getattr(chat_log.content[-1], "role", None) == "tool_result"
            ):
                use_tools = None
            return await async_responses_create(
                client,
                model=model,
                input_items=input_items,
                # Never send instructions with previous_response_id (xAI).
                instructions=instructions if previous_response_id is None else None,
                max_tokens=options.get(CONF_MAX_TOKENS, default_max_tokens),
                temperature=options.get(
                    CONF_TEMPERATURE, RECOMMENDED_TEMPERATURE
                ),
                top_p=options.get(CONF_TOP_P, RECOMMENDED_TOP_P),
                tools=use_tools,
                reasoning_effort=options.get(CONF_REASONING_EFFORT),
                prompt_cache_key=chat_log.conversation_id,
                previous_response_id=previous_response_id,
                text=use_text,
                include=include,
                store=True if use_memory else None,
            )

        # Cross-turn memory reject → one full-history retry *outside* the
        # tool-iteration budget so the cap is not consumed by the retry.
        if chained_from_memory:
            try:
                response = await _create_responses_once()
            except openai.OpenAIError as err:
                if not is_previous_response_rejected(err):
                    raise
                LOGGER.warning(
                    "previous_response_id rejected (%s); "
                    "retrying once with full history",
                    exception_log_meta(err),
                )
                LOGGER.debug("previous_response_id rejected detail: %s", err)
                if memory_store is not None and chat_log.conversation_id:
                    memory_store.clear(
                        chat_log.conversation_id, subentry_id=memory_subentry
                    )
                previous_response_id = None
                input_items = list(full_input_items)
                instructions = full_instructions
                replay_base = list(full_input_items)
                chained_from_memory = False
                response = await _create_responses_once()
            # Seed the loop with this first response (skip re-calling create).
            first_response: Any | None = response
            chained_from_memory = False
        else:
            first_response = None

        for _iteration in range(max_iterations):
            if first_response is not None:
                response = first_response
                first_response = None
            else:
                try:
                    response = await _create_responses_once()
                except openai.OpenAIError:
                    raise

            if (
                use_memory
                and memory_store is not None
                and chat_log.conversation_id
            ):
                if not memory_chainable:
                    # Documents (deleted Files API ids) or unreliable Assist
                    # exposure — never leave a chainable id.
                    memory_store.clear(
                        chat_log.conversation_id, subentry_id=memory_subentry
                    )
                else:
                    new_id = getattr(response, "id", None)
                    if new_id:
                        memory_store.put(
                            chat_log.conversation_id,
                            str(new_id),
                            memory_fp,
                            subentry_id=memory_subentry,
                            had_documents=False,
                        )

            p_tok, c_tok, cached_tok = extract_usage(response)
            # Code-interpreter tool fees are opt-in only. Do not adjust cost
            # for inline Live Search / document Responses turns when CI is off
            # (would change estimated-cost sensors for existing users).
            extra_cost = 0.0
            input_price: float | None = None
            output_price: float | None = None
            if code_interpreter:
                provider_cost = extract_usage_cost_usd(response)
                if provider_cost is not None:
                    # cost_in_usd_ticks already includes tokens + tools — use
                    # it as the whole USD amount (zero out default token prices).
                    extra_cost = provider_cost
                    input_price = 0.0
                    output_price = 0.0
                else:
                    extra_cost = estimate_code_interpreter_cost_usd(response)
                code_calls = extract_code_execution_call_count(response)
                if code_calls or extract_server_side_tool_usage(response):
                    LOGGER.debug(
                        "code_interpreter usage=%s code_calls=%s "
                        "extra_cost=$%.4f provider_cost=%s",
                        extract_server_side_tool_usage(response),
                        code_calls,
                        extra_cost,
                        (
                            f"${provider_cost:.4f}"
                            if provider_cost is not None
                            else "n/a"
                        ),
                    )
            await self._record_usage(
                model,
                p_tok,
                c_tok,
                service=service,
                cached_tokens=cached_tok,
                extra_cost_usd=extra_cost,
                input_price_per_m=input_price,
                output_price_per_m=output_price,
            )
            if response.usage:
                chat_log.async_trace(
                    {
                        "stats": {
                            "input_tokens": getattr(
                                response.usage, "input_tokens", None
                            )
                            or getattr(response.usage, "prompt_tokens", 0)
                            or 0,
                            "output_tokens": getattr(
                                response.usage, "output_tokens", None
                            )
                            or getattr(response.usage, "completion_tokens", 0)
                            or 0,
                        }
                    }
                )

            function_calls = extract_responses_function_calls(response)
            text = extract_responses_text(response)
            if show_citations and not function_calls:
                text = text + format_citations(extract_responses_citations(response))
            # If the model produced no assistant text, surface interpreter logs.
            if not text and code_interpreter and not function_calls:
                text = format_code_interpreter_output_text(response)
            elif code_interpreter:
                ci_summary = format_code_interpreter_output_text(response)
                if ci_summary:
                    LOGGER.debug("code_interpreter outputs:\n%s", ci_summary)
            if text:
                last_text = text

            if not function_calls:
                if text:
                    await self._async_deliver_assistant_text(
                        chat_log, agent_id, text
                    )
                    if working_messages is not None:
                        working_messages.append(
                            {"role": "assistant", "content": text}
                        )
                return

            # Build ToolInputs for HA; seed parse errors like Chat Completions path.
            mock_tcs = [
                SimpleNamespace(
                    id=fc["call_id"],
                    function=SimpleNamespace(
                        name=fc["name"], arguments=fc["arguments"]
                    ),
                )
                for fc in function_calls
            ]
            ha_tool_calls, parse_errors = self._openai_tool_calls_to_ha(mock_tcs)
            assistant_content = conversation.AssistantContent(
                agent_id=agent_id,
                content=text or None,
                tool_calls=ha_tool_calls,
            )
            tool_call_tasks: dict[str, Any] | None = None
            if parse_errors:

                async def _const_result(payload: dict[str, Any]) -> Any:
                    if ToolResult is not None:
                        return ToolResult(data=payload, error=True)
                    return payload

                tool_call_tasks = {
                    call_id: self.hass.async_create_task(
                        _const_result(payload),
                        name=f"llm_tool_parse_error_{call_id}",
                    )
                    for call_id, payload in parse_errors.items()
                }

            function_outputs: list[dict[str, Any]] = []
            if working_messages is not None:
                working_messages.append(
                    {
                        "role": "assistant",
                        "content": text or None,
                        "tool_calls": [
                            {
                                "id": fc["call_id"],
                                "type": "function",
                                "function": {
                                    "name": fc["name"],
                                    "arguments": fc["arguments"],
                                },
                            }
                            for fc in function_calls
                        ],
                    }
                )

            async for tool_response in chat_log.async_add_assistant_content(
                assistant_content,
                tool_call_tasks=tool_call_tasks,
            ):
                tool_result = getattr(tool_response, "result", None)
                if tool_result is None:
                    tool_result = getattr(tool_response, "tool_result", None)
                payload = _tool_result_payload(tool_result)
                function_outputs.append(
                    {
                        "type": "function_call_output",
                        "call_id": tool_response.tool_call_id,
                        "output": payload,
                    }
                )
                if working_messages is not None:
                    working_messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tool_response.tool_call_id,
                            "content": payload,
                        }
                    )

            previous_response_id = getattr(response, "id", None) or None
            if previous_response_id:
                input_items = function_outputs
                instructions = None
            else:
                # Provider omitted id — replay base + server-side output
                # (web_search_call / reasoning / function_call) + our outputs
                # so earlier search context survives.
                LOGGER.debug(
                    "Responses id missing; replaying output items including "
                    "server-side search/reasoning"
                )
                replay_base.extend(responses_output_to_input_items(response))
                replay_base.extend(function_outputs)
                input_items = list(replay_base)
                instructions = None
                previous_response_id = None

        # Match Chat Completions: stop after the cap and keep what we have.
        LOGGER.warning(
            "Exceeded maximum tool iterations (%s) with inline live search; "
            "returning best answer so far",
            max_iterations,
        )
        if last_text:
            await self._async_deliver_assistant_text(chat_log, agent_id, last_text)
            if working_messages is not None:
                working_messages.append({"role": "assistant", "content": last_text})

    async def _async_tool_loop_stream(
        self,
        *,
        chat_log: conversation.ChatLog,
        working_messages: list[dict[str, Any]] | None,
        client: Any,
        agent_id: str,
        service: str,
        model: str,
        default_max_tokens: int,
        options: dict[str, Any],
        completion_kwargs: dict[str, Any],
    ) -> None:
        """One streaming Chat Completions turn into the HA delta chat log."""
        try:
            stream = await async_chat_completion_stream(client, **completion_kwargs)
        except openai.OpenAIError:
            raise

        state = ChatCompletionStreamState()
        contents: list[Any] = []
        try:
            async for content in chat_log.async_add_delta_content_stream(
                agent_id,
                transform_chat_completion_stream(
                    # Remap raw httpx transport errors from *reading* the
                    # upstream stream so Assist still falls back (MF1 / #82).
                    # HA tool exceptions stay outside this wrapper.
                    map_upstream_stream_transport_errors(stream),
                    parse_tool_calls=self._openai_tool_calls_to_ha,
                    state=state,
                ),
            ):
                contents.append(content)
        finally:
            # OpenAI AsyncStream only auto-closes when the body is read to
            # completion; mid-stream errors / early cancel must close explicitly.
            await _async_close_stream(stream)

        if working_messages is not None:
            for content in contents:
                if (
                    isinstance(content, conversation.AssistantContent)
                    and content.tool_calls
                    and state.raw_tool_calls
                ):
                    # Prefer original argument strings from the stream so
                    # parse-error payloads keep the raw JSON the model sent.
                    working_messages.append(
                        {
                            "role": "assistant",
                            "content": content.content,
                            "tool_calls": [
                                {
                                    "id": tc.id,
                                    "type": "function",
                                    "function": {
                                        "name": tc.function.name,
                                        "arguments": tc.function.arguments,
                                    },
                                }
                                for tc in state.raw_tool_calls
                            ],
                        }
                    )
                    continue
                working_messages.extend(convert_content_to_param(content))

        usage_holder = SimpleNamespace(usage=state.usage) if state.usage else None
        p_tok, c_tok, cached_tok = (
            extract_usage(usage_holder) if usage_holder is not None else (0, 0, 0)
        )
        if state.usage is not None:
            prompt = getattr(state.usage, "prompt_tokens", None)
            completion = getattr(state.usage, "completion_tokens", None)
            if prompt is None and isinstance(state.usage, dict):
                prompt = state.usage.get("prompt_tokens")
            if completion is None and isinstance(state.usage, dict):
                completion = state.usage.get("completion_tokens")
            chat_log.async_trace(
                {
                    "stats": {
                        "input_tokens": int(prompt or 0),
                        "output_tokens": int(completion or 0),
                    }
                }
            )
        await self._record_usage(
            model,
            p_tok,
            c_tok,
            service=service,
            cached_tokens=cached_tok,
        )

        if state.finish_reason == "length":
            raise TokenLengthExceededError(
                options.get(CONF_MAX_TOKENS, default_max_tokens)
            )

    async def _async_tool_loop(
        self,
        *,
        chat_log: conversation.ChatLog,
        messages: list[dict[str, Any]] | None,
        model: str,
        options: dict[str, Any],
        client: Any,
        agent_id: str,
        service: str,
        response_format: dict[str, Any] | None,
        attachment_parts: list[dict[str, Any]] | None,
        max_iterations: int,
        skip_json_strip: bool,
    ) -> None:
        """Run chat completion tool iterations for one model."""
        working_messages = messages
        default_max_tokens = (
            RECOMMENDED_AI_TASK_MAX_TOKENS
            if service == "ai_task"
            else RECOMMENDED_MAX_TOKENS
        )

        for _iteration in range(max_iterations):
            if working_messages is None:
                request_messages = self._messages_from_chat_log(
                    chat_log, attachment_parts=attachment_parts
                )
            else:
                request_messages = list(working_messages)
                if attachment_parts:
                    # Re-apply on every Chat Completions round for this turn
                    # (#84). Each iteration rebuilds from working_messages
                    # (text-only history); merging into a request copy keeps
                    # the image/file parts present exactly once per request
                    # without mutating working_messages or clearing parts.
                    for i in range(len(request_messages) - 1, -1, -1):
                        if request_messages[i].get("role") == "user":
                            content = request_messages[i].get("content")
                            if isinstance(content, str):
                                request_messages[i] = {
                                    **request_messages[i],
                                    "content": [
                                        {"type": "text", "text": content},
                                        *attachment_parts,
                                    ],
                                }
                            elif isinstance(content, list):
                                request_messages[i] = {
                                    **request_messages[i],
                                    "content": [*content, *attachment_parts],
                                }
                            break

            tools: list[dict[str, Any]] | None = None
            if chat_log.llm_api:
                tools = []
                for tool in chat_log.llm_api.tools:
                    try:
                        tools.append(
                            format_tool(tool, chat_log.llm_api.custom_serializer)
                        )
                    except Exception as err:  # noqa: BLE001
                        LOGGER.warning(
                            "Skipping tool %s due to schema error: %s",
                            getattr(tool, "name", "?"),
                            exception_log_meta(err),
                        )
                        LOGGER.debug(
                            "Skipping tool %s schema error detail: %s",
                            getattr(tool, "name", "?"),
                            err,
                        )
                if not tools:
                    tools = None

            # xAI Grok 4 supports response_format together with function tools.
            # After tool results, drop tools so the model emits the structured
            # final answer rather than another tool call.
            post_tool = bool(
                chat_log.content
                and getattr(chat_log.content[-1], "role", None) == "tool_result"
            )
            if response_format and post_tool:
                use_tools = None
            else:
                use_tools = tools
            use_response_format = response_format

            completion_kwargs: dict[str, Any] = {
                "model": model,
                "messages": request_messages,
                "max_tokens": options.get(CONF_MAX_TOKENS, default_max_tokens),
                "top_p": options.get(CONF_TOP_P, RECOMMENDED_TOP_P),
                "temperature": options.get(
                    CONF_TEMPERATURE, RECOMMENDED_TEMPERATURE
                ),
                "tools": use_tools,
                "tool_choice": "auto" if use_tools else None,
                # Unset / missing => omit (provider default). Only an
                # explicit stored Low/Medium/High is sent (#42 / #44).
                "reasoning_effort": options.get(CONF_REASONING_EFFORT),
                "user": chat_log.conversation_id,
                "prompt_cache_key": chat_log.conversation_id,
                "response_format": use_response_format,
            }

            # Assist streaming: conversation entity sets supports_streaming;
            # AI Task / services keep the non-streaming path. Guard the HA
            # API so older cores without delta streaming still work.
            use_stream = (
                service == "conversation"
                and bool(getattr(self, "supports_streaming", False))
                and hasattr(chat_log, "async_add_delta_content_stream")
            )

            if use_stream:
                await self._async_tool_loop_stream(
                    chat_log=chat_log,
                    working_messages=working_messages,
                    client=client,
                    agent_id=agent_id,
                    service=service,
                    model=model,
                    default_max_tokens=default_max_tokens,
                    options=options,
                    completion_kwargs=completion_kwargs,
                )
                if not chat_log.unresponded_tool_results:
                    break
                continue

            try:
                result = await async_chat_completion(client, **completion_kwargs)
            except openai.OpenAIError:
                raise

            choice = result.choices[0]
            message = choice.message
            p_tok, c_tok, cached_tok = extract_usage(result)

            if getattr(message, "tool_calls", None):
                ha_tool_calls, parse_errors = self._openai_tool_calls_to_ha(
                    message.tool_calls
                )
                assistant_content = conversation.AssistantContent(
                    agent_id=agent_id,
                    content=message.content or "",
                    tool_calls=ha_tool_calls,
                )
                tool_messages: list[dict[str, Any]] = [
                    {
                        "role": "assistant",
                        "content": message.content,
                        "tool_calls": [
                            {
                                "id": tc.id,
                                "type": "function",
                                "function": {
                                    "name": tc.function.name,
                                    "arguments": tc.function.arguments,
                                },
                            }
                            for tc in message.tool_calls
                        ],
                    }
                ]

                # Pre-seed error results for malformed arg JSON so the tool
                # is never executed with empty/guessed args (restores v1.8
                # behavior). HA 2026.10+ requires llm.ToolResult; older HA
                # accepts a plain dict.
                tool_call_tasks: dict[str, Any] | None = None
                if parse_errors:

                    async def _const_result(payload: dict[str, Any]) -> Any:
                        if ToolResult is not None:
                            return ToolResult(data=payload, error=True)
                        return payload

                    tool_call_tasks = {
                        call_id: self.hass.async_create_task(
                            _const_result(payload),
                            name=f"llm_tool_parse_error_{call_id}",
                        )
                        for call_id, payload in parse_errors.items()
                    }

                async for tool_response in chat_log.async_add_assistant_content(
                    assistant_content,
                    tool_call_tasks=tool_call_tasks,
                ):
                    tool_result = getattr(tool_response, "result", None)
                    if tool_result is None:
                        tool_result = getattr(tool_response, "tool_result", None)
                    tool_messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tool_response.tool_call_id,
                            "content": _tool_result_payload(tool_result),
                        }
                    )

                if working_messages is not None:
                    working_messages.extend(tool_messages)
                await self._record_usage(
                    model,
                    p_tok,
                    c_tok,
                    service=service,
                    cached_tokens=cached_tok,
                )
                continue

            raw_text = message.content or ""
            full_response = (
                raw_text if skip_json_strip else _strip_json_from_response(raw_text)
            )
            if full_response or skip_json_strip:
                async for _ in chat_log.async_add_assistant_content(
                    conversation.AssistantContent(
                        agent_id=agent_id, content=full_response
                    )
                ):
                    pass
                if working_messages is not None:
                    working_messages.append(
                        {"role": "assistant", "content": full_response}
                    )

            if result.usage:
                chat_log.async_trace(
                    {
                        "stats": {
                            "input_tokens": result.usage.prompt_tokens,
                            "output_tokens": result.usage.completion_tokens,
                        }
                    }
                )
            await self._record_usage(
                model,
                p_tok,
                c_tok,
                service=service,
                cached_tokens=cached_tok,
            )

            if choice.finish_reason == "length":
                raise TokenLengthExceededError(
                    options.get(CONF_MAX_TOKENS, default_max_tokens)
                )
            break
