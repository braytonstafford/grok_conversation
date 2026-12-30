"""Shared xAI API helpers (chat completions + Responses live search)."""

from __future__ import annotations

import asyncio
import json
import re
from datetime import date
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import openai
from homeassistant.exceptions import HomeAssistantError


def is_xai_auth_error(err: BaseException) -> bool:
    """Return True when an OpenAI SDK error means the xAI API key is rejected.

    xAI's live ``GET /v1/models`` often returns HTTP 400 ``invalid-argument``
    with an "Incorrect API key provided" message (SDK: ``BadRequestError``)
    instead of 401. Permission / blocked-key failures use 403
    (``PermissionDeniedError``). Only those specific 400s count as auth
    failures — other BadRequestErrors do not.
    """
    if isinstance(err, openai.AuthenticationError):
        return True
    if isinstance(err, openai.PermissionDeniedError):
        return True
    if not isinstance(err, openai.BadRequestError):
        return False

    pieces: list[str] = []
    body = getattr(err, "body", None)
    if isinstance(body, str):
        pieces.append(body)
    elif isinstance(body, dict):
        for key in ("error", "message", "code"):
            value = body.get(key)
            if value is not None:
                pieces.append(str(value))
        pieces.append(str(body))
    pieces.append(str(err))

    lowered = " ".join(pieces).lower()
    return "incorrect api key" in lowered or "invalid api key" in lowered

from .log_privacy import exception_log_meta, format_ha_error
from .const import (
    CODE_INTERPRETER_USD_PER_CALL,
    CONF_SEARCH_ALLOWED_DOMAINS,
    CONF_SEARCH_ALLOWED_X_HANDLES,
    CONF_SEARCH_EXCLUDED_DOMAINS,
    CONF_SEARCH_EXCLUDED_X_HANDLES,
    CONF_SEARCH_FROM_DATE,
    CONF_SEARCH_TO_DATE,
    COST_USD_TICKS_PER_DOLLAR,
    DOCUMENT_ATTACHMENT_EXTENSIONS,
    DOCUMENT_ATTACHMENT_MIME_TYPES,
    DOCUMENT_MAX_BYTES,
    DOCUMENT_UPLOAD_EXPIRES_SECONDS,
    LIVE_SEARCH_FULL,
    LIVE_SEARCH_OFF,
    LIVE_SEARCH_STRATEGY_INLINE,
    LIVE_SEARCH_STRATEGY_OPTIONS,
    LIVE_SEARCH_STRATEGY_PRESEARCH,
    LIVE_SEARCH_WEB,
    LIVE_SEARCH_X,
    LOGGER,
    RECOMMENDED_CHAT_MODEL,
    RECOMMENDED_FALLBACK_MODEL,
    RECOMMENDED_FAST_MODEL,
    RECOMMENDED_LIVE_SEARCH_STRATEGY,
    RETIRED_MODELS,
    SEARCH_DOMAIN_FILTER_MAX,
    SEARCH_X_HANDLE_FILTER_MAX,
)

# Responses API include value for code_interpreter stdout/stderr (docs.grok.com).
CODE_INTERPRETER_INCLUDE_OUTPUTS = "code_interpreter_call.outputs"
CODE_INTERPRETER_TOOL_TYPE = "code_interpreter"
CODE_INTERPRETER_CALL_TYPE = "code_interpreter_call"
SERVER_SIDE_TOOL_CODE_EXECUTION = "SERVER_SIDE_TOOL_CODE_EXECUTION"

_LIST_SPLIT_RE = re.compile(r"[\s,;\n]+")
# Bare domain: labels of alnum/hyphen, at least one dot (e.g. docs.x.ai).
_DOMAIN_RE = re.compile(
    r"^(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+[a-z]{2,}$",
    re.IGNORECASE,
)
# X handle without @: letters, digits, underscore (max 15 per X rules; allow a
# little headroom for future changes, still reject URLs/paths).
_X_HANDLE_RE = re.compile(r"^[A-Za-z0-9_]{1,30}$")

# Substrings that mark non-chat models returned by GET /v1/models
_NON_CHAT_MODEL_MARKERS: tuple[str, ...] = (
    "imagine",
    "image",
    "video",
    "tts",
    "stt",
    "voice",
    "embedding",
    "embed",
    "whisper",
    "moderation",
    "realtime",
    "audio",
    "speech",
)

# Known-good fallbacks if the models API is unreachable (current models only).
_FALLBACK_CHAT_MODELS: tuple[str, ...] = (
    RECOMMENDED_CHAT_MODEL,
    RECOMMENDED_FAST_MODEL,
    RECOMMENDED_FALLBACK_MODEL,
    "grok-4.7",
    "grok-4.6",
    "grok-4.5",
    "grok-4.5-latest",
    "grok-4.3",
    "grok-4-latest",
    "grok-4",
)


def is_chat_model_id(model_id: str) -> bool:
    """Return True if model_id looks like a text/chat LLM (not image/voice/etc.)."""
    mid = (model_id or "").strip().lower()
    if not mid:
        return False
    if any(marker in mid for marker in _NON_CHAT_MODEL_MARKERS):
        return False
    # xAI chat models are grok-* (and occasionally bare aliases)
    if mid.startswith("grok"):
        return True
    # Allow unknown future text models that don't match exclude list
    # but skip obvious non-ids
    if mid.startswith(("ft:", "text-", "code-")):
        return True
    return False


def filter_chat_model_ids(model_ids: list[str]) -> list[str]:
    """Filter + de-dupe + sort chat-capable model ids."""
    seen: set[str] = set()
    out: list[str] = []
    for mid in model_ids:
        if not isinstance(mid, str):
            continue
        name = mid.strip()
        if (
            not name
            or name in seen
            or name in RETIRED_MODELS
            or not is_chat_model_id(name)
        ):
            continue
        seen.add(name)
        out.append(name)

    def _sort_key(name: str) -> tuple:
        # Prefer "latest" / higher major versions first-ish, then alpha
        lower = name.lower()
        latest = 0 if "latest" in lower else 1
        return (latest, lower)

    out.sort(key=_sort_key)
    return out


async def async_list_chat_models(client: openai.AsyncClient) -> list[str]:
    """Fetch chat-capable model ids from xAI GET /v1/models.

    Filters out image/video/voice/embedding models. Falls back to a static
    known list if the API call fails so Options still works offline.
    """
    try:
        page = await client.models.list()
        raw_ids: list[str] = []
        data = getattr(page, "data", None) or page
        for item in data:
            mid = getattr(item, "id", None)
            if mid is None and isinstance(item, dict):
                mid = item.get("id")
            if mid:
                raw_ids.append(str(mid))
        models = filter_chat_model_ids(raw_ids)
        if models:
            LOGGER.debug("xAI chat models: %s", models)
            return models
        LOGGER.warning("xAI models list returned no chat models; using fallbacks")
    except Exception as err:  # noqa: BLE001
        LOGGER.warning(
            "Could not list xAI models (%s); using fallbacks",
            exception_log_meta(err),
        )
        LOGGER.debug("Could not list xAI models detail: %s", err)

    return filter_chat_model_ids(list(_FALLBACK_CHAT_MODELS))


def normalize_search_domain(value: str) -> str | None:
    """Return a bare hostname suitable for web_search filters, or None.

    Strips scheme, credentials, port, path/query/fragment, and a leading
    ``www.``. Rejects wildcards and non-domain strings.
    """
    text = (value or "").strip()
    if not text or "*" in text:
        return None
    # urlparse needs a scheme for netloc; bare hosts go through path otherwise.
    candidate = text if "://" in text else f"//{text}"
    parsed = urlparse(candidate)
    host = (parsed.hostname or "").strip(".").lower()
    if host.startswith("www."):
        host = host[4:]
    if not host or not _DOMAIN_RE.match(host):
        LOGGER.warning("Ignoring invalid search domain %r", value)
        return None
    return host


def normalize_x_handle(value: str) -> str | None:
    """Return an X handle without @, or None when invalid."""
    text = (value or "").strip().lstrip("@")
    # Users sometimes paste profile URLs — take the last path segment.
    if "://" in text or "/" in text:
        path = urlparse(text if "://" in text else f"https://x.com/{text}").path
        text = path.rstrip("/").rsplit("/", 1)[-1]
        text = text.lstrip("@")
    if not text or not _X_HANDLE_RE.match(text):
        LOGGER.warning("Ignoring invalid X handle %r", value)
        return None
    return text


def parse_csv_list(
    value: str | list[str] | None,
    *,
    max_items: int,
    strip_at: bool = False,
    kind: str | None = None,
) -> list[str]:
    """Parse a comma/newline-separated option into a capped string list.

    ``kind`` of ``domain`` / ``x_handle`` applies format sanitization and drops
    invalid entries. Other kinds keep the previous strip/@ behavior.
    """
    if value is None:
        return []
    if isinstance(value, list):
        raw_items = [str(item).strip() for item in value]
    else:
        text = str(value).strip()
        if not text:
            return []
        raw_items = [part.strip() for part in _LIST_SPLIT_RE.split(text)]
    out: list[str] = []
    seen: set[str] = set()
    for item in raw_items:
        if not item:
            continue
        if kind == "domain":
            cleaned = normalize_search_domain(item)
        elif kind == "x_handle":
            cleaned = normalize_x_handle(item)
        else:
            cleaned = item.lstrip("@") if strip_at else item
        if not cleaned or cleaned in seen:
            continue
        seen.add(cleaned)
        out.append(cleaned)
        if len(out) >= max_items:
            break
    return out


def normalize_search_date(value: str | None) -> str | None:
    """Return a real calendar YYYY-MM-DD, or None when unset / invalid."""
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    try:
        return date.fromisoformat(text).isoformat()
    except ValueError:
        LOGGER.warning(
            "Ignoring invalid search date %r (expected real YYYY-MM-DD)", text
        )
        return None


def search_filters_from_options(options: dict[str, Any] | None) -> dict[str, Any]:
    """Extract optional Live Search filter kwargs from entry options."""
    opts = options or {}
    from_date = normalize_search_date(opts.get(CONF_SEARCH_FROM_DATE))
    to_date = normalize_search_date(opts.get(CONF_SEARCH_TO_DATE))
    if from_date and to_date and from_date > to_date:
        LOGGER.warning(
            "Ignoring X search date range %s → %s (from_date after to_date)",
            from_date,
            to_date,
        )
        from_date = None
        to_date = None
    return {
        "allowed_domains": parse_csv_list(
            opts.get(CONF_SEARCH_ALLOWED_DOMAINS),
            max_items=SEARCH_DOMAIN_FILTER_MAX,
            kind="domain",
        ),
        "excluded_domains": parse_csv_list(
            opts.get(CONF_SEARCH_EXCLUDED_DOMAINS),
            max_items=SEARCH_DOMAIN_FILTER_MAX,
            kind="domain",
        ),
        "allowed_x_handles": parse_csv_list(
            opts.get(CONF_SEARCH_ALLOWED_X_HANDLES),
            max_items=SEARCH_X_HANDLE_FILTER_MAX,
            kind="x_handle",
        ),
        "excluded_x_handles": parse_csv_list(
            opts.get(CONF_SEARCH_EXCLUDED_X_HANDLES),
            max_items=SEARCH_X_HANDLE_FILTER_MAX,
            kind="x_handle",
        ),
        "from_date": from_date,
        "to_date": to_date,
    }


def normalize_live_search_strategy(value: Any) -> str:
    """Return a valid live-search strategy; missing/unknown → presearch (BC)."""
    if value is None:
        return RECOMMENDED_LIVE_SEARCH_STRATEGY
    strategy = str(value).strip().lower()
    if strategy in LIVE_SEARCH_STRATEGY_OPTIONS:
        return strategy
    if strategy in ("two-pass", "two_pass", "legacy", "brief"):
        return LIVE_SEARCH_STRATEGY_PRESEARCH
    if strategy in ("in_loop", "in-loop", "mixed", "tools"):
        return LIVE_SEARCH_STRATEGY_INLINE
    LOGGER.warning(
        "Unknown live_search_strategy %r; using %s",
        value,
        RECOMMENDED_LIVE_SEARCH_STRATEGY,
    )
    return RECOMMENDED_LIVE_SEARCH_STRATEGY


def chat_tool_to_responses_function(tool: dict[str, Any]) -> dict[str, Any]:
    """Convert a Chat Completions function tool dict to Responses flat format."""
    if tool.get("type") == "function" and isinstance(tool.get("function"), dict):
        fn = tool["function"]
        return {
            "type": "function",
            "name": fn.get("name") or "",
            "description": fn.get("description") or "",
            "parameters": fn.get("parameters")
            or {"type": "object", "properties": {}},
        }
    # Already flat / Responses-shaped
    if tool.get("type") == "function" and "name" in tool:
        return {
            "type": "function",
            "name": tool.get("name") or "",
            "description": tool.get("description") or "",
            "parameters": tool.get("parameters")
            or {"type": "object", "properties": {}},
        }
    return tool


def normalize_attachment_mime(mime_type: str | None) -> str:
    """Normalize a declared attachment MIME (strip params, lowercase)."""
    mime = (mime_type or "").partition(";")[0].strip().lower()
    if mime == "image/jpg":
        return "image/jpeg"
    if mime in {"text/x-markdown", "text/x-web-markdown"}:
        return "text/markdown"
    return mime


def is_document_attachment_mime(mime_type: str | None, path: Path | None = None) -> bool:
    """Return True when MIME/extension is an allowed document attachment."""
    mime = normalize_attachment_mime(mime_type)
    if mime in DOCUMENT_ATTACHMENT_MIME_TYPES:
        return True
    if mime.startswith("text/"):
        return True
    if path is not None and path.suffix.lower() in DOCUMENT_ATTACHMENT_EXTENSIONS:
        return True
    return False


def sniff_pdf_bytes(data: bytes) -> bool:
    """Return True when ``data`` starts with a PDF magic header."""
    return data.startswith(b"%PDF")


def content_parts_to_responses(
    parts: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Remap Chat Completions content parts to Responses input_* shapes.

    ``image_url`` → ``input_image``, ``text`` → ``input_text``, ``input_file``
    (and already-Responses parts) pass through.
    """
    out: list[dict[str, Any]] = []
    for part in parts:
        if not isinstance(part, dict):
            continue
        ptype = part.get("type")
        if ptype in ("input_file", "input_image", "input_text"):
            out.append(dict(part))
            continue
        if ptype == "text":
            out.append({"type": "input_text", "text": str(part.get("text") or "")})
            continue
        if ptype == "image_url":
            image = part.get("image_url")
            url = ""
            detail = "auto"
            if isinstance(image, dict):
                url = str(image.get("url") or "")
                detail = str(image.get("detail") or "auto")
            elif isinstance(image, str):
                url = image
            out.append(
                {
                    "type": "input_image",
                    "image_url": url,
                    "detail": detail,
                }
            )
            continue
        # Unknown part — keep best-effort so callers can debug upstream.
        out.append(dict(part))
    return out


def chat_messages_to_responses_input(
    messages: list[dict[str, Any]],
    *,
    system_prompt: str | None = None,
) -> tuple[list[dict[str, Any]], str | None]:
    """Convert chat-style messages to Responses ``input`` + ``instructions``."""
    input_items: list[dict[str, Any]] = []
    sys_parts: list[str] = []
    if system_prompt:
        sys_parts.append(system_prompt)
    for msg in messages:
        role = msg.get("role")
        content = msg.get("content")
        if role == "system":
            if isinstance(content, str) and content:
                sys_parts.append(content)
            continue
        if role == "tool":
            # Prior tool results from Chat Completions history → function_call_output
            call_id = msg.get("tool_call_id") or ""
            if call_id:
                input_items.append(
                    {
                        "type": "function_call_output",
                        "call_id": call_id,
                        "output": str(content or ""),
                    }
                )
            continue
        if role == "assistant" and msg.get("tool_calls"):
            # Replay prior assistant function calls when rebuilding history
            if isinstance(content, str) and content:
                input_items.append({"role": "assistant", "content": content})
            for tc in msg.get("tool_calls") or []:
                fn = tc.get("function") if isinstance(tc, dict) else None
                if not isinstance(fn, dict):
                    continue
                input_items.append(
                    {
                        "type": "function_call",
                        "call_id": tc.get("id") or "",
                        "name": fn.get("name") or "",
                        "arguments": fn.get("arguments") or "{}",
                    }
                )
            continue
        if role not in ("user", "assistant"):
            continue
        if isinstance(content, list):
            input_items.append(
                {"role": role, "content": content_parts_to_responses(content)}
            )
        else:
            input_items.append({"role": role, "content": str(content or "")})
    instructions = "\n\n".join(sys_parts) if sys_parts else None
    return input_items, instructions


async def async_upload_file_for_chat(
    client: Any,
    path: Path,
    *,
    filename: str | None = None,
    max_bytes: int = DOCUMENT_MAX_BYTES,
) -> str:
    """Upload a local file to xAI Files API; return ``file_id``.

    Local HA media cannot be referenced by public URL, so document
    attachments must be uploaded before ``input_file`` can reference them.
    Files auto-expire after ``DOCUMENT_UPLOAD_EXPIRES_SECONDS``.
    """
    name = filename or path.name

    def _stat_and_read() -> tuple[int, bytes]:
        if not path.exists():
            raise HomeAssistantError(f"`{path}` does not exist")
        size = path.stat().st_size
        if size == 0:
            raise HomeAssistantError(f"Document `{path.name}` is empty")
        if size > max_bytes:
            raise HomeAssistantError(
                f"Document `{path.name}` is {size} bytes; limit is "
                f"{max_bytes} bytes (50 MB)"
            )
        return size, path.read_bytes()

    size, data = await asyncio.to_thread(_stat_and_read)
    create_kwargs: dict[str, Any] = {
        "file": (name, data),
        "purpose": "user_data",
        "expires_after": {
            "anchor": "created_at",
            "seconds": DOCUMENT_UPLOAD_EXPIRES_SECONDS,
        },
    }
    try:
        uploaded = await client.files.create(**create_kwargs)
    except TypeError:
        # Older openai SDKs (HA 2026.7 / openai 2.21) may omit expires_after.
        create_kwargs.pop("expires_after", None)
        try:
            uploaded = await client.files.create(**create_kwargs)
        except openai.OpenAIError as err:
            LOGGER.debug(
                "Failed to upload document `%s` to xAI detail: %s",
                name,
                err,
                exc_info=True,
            )
            # HA may log str(exception) at ERROR (AI Task / scripts); keep
            # the raised message metadata-only and suppress __cause__.
            raise HomeAssistantError(
                format_ha_error(f"Failed to upload document `{name}` to xAI", err)
            ) from None
    except openai.OpenAIError as err:
        LOGGER.debug(
            "Failed to upload document `%s` to xAI detail: %s",
            name,
            err,
            exc_info=True,
        )
        raise HomeAssistantError(
            format_ha_error(f"Failed to upload document `{name}` to xAI", err)
        ) from None

    file_id = getattr(uploaded, "id", None)
    if not file_id:
        raise HomeAssistantError(
            f"xAI file upload for `{name}` returned no file id"
        )
    LOGGER.debug("Uploaded document %s as %s (%s bytes)", name, file_id, size)
    return str(file_id)


async def async_delete_uploaded_files(
    client: Any, file_ids: list[str] | None
) -> None:
    """Best-effort delete of Files API uploads; never raises.

    Callers should still set ``expires_after`` on upload as a backstop.
    """
    if not file_ids:
        return
    delete = getattr(getattr(client, "files", None), "delete", None)
    if delete is None:
        LOGGER.debug("No client.files.delete; skipping cleanup of %s", file_ids)
        return
    for file_id in file_ids:
        try:
            await delete(file_id)
            LOGGER.debug("Deleted uploaded xAI file %s", file_id)
        except Exception as err:  # noqa: BLE001 — cleanup must not raise
            LOGGER.debug("Failed to delete uploaded xAI file %s: %s", file_id, err)


def extract_responses_function_calls(response: Any) -> list[dict[str, str]]:
    """Return client-side function_call items from a Responses payload.

    Server tools (``web_search`` / ``x_search``) are executed by xAI and do
    not appear here. Each item is ``{call_id, name, arguments}``.
    """
    calls: list[dict[str, str]] = []
    output = getattr(response, "output", None) or []
    for item in output:
        item_type = getattr(item, "type", None)
        if item_type is None and isinstance(item, dict):
            item_type = item.get("type")
        if item_type != "function_call":
            continue
        if isinstance(item, dict):
            call_id = str(item.get("call_id") or item.get("id") or "")
            name = str(item.get("name") or "")
            arguments = item.get("arguments") or "{}"
        else:
            call_id = str(
                getattr(item, "call_id", None) or getattr(item, "id", None) or ""
            )
            name = str(getattr(item, "name", None) or "")
            arguments = getattr(item, "arguments", None) or "{}"
        if not isinstance(arguments, str):
            try:
                arguments = json.dumps(arguments)
            except TypeError:
                arguments = "{}"
        if call_id and name:
            calls.append(
                {"call_id": call_id, "name": name, "arguments": arguments}
            )
    return calls


def responses_output_item_to_input(item: Any) -> dict[str, Any] | None:
    """Serialize a Responses ``output`` item for replay as ``input``.

    Used when ``previous_response_id`` is missing so server-side search /
    reasoning items are not dropped from the next turn.
    """
    if item is None:
        return None
    if isinstance(item, dict):
        return dict(item)
    dump = getattr(item, "model_dump", None)
    if callable(dump):
        try:
            data = dump(exclude_none=True)
            if isinstance(data, dict) and data.get("type"):
                return data
        except Exception:  # noqa: BLE001
            pass

    item_type = getattr(item, "type", None)
    if not item_type:
        return None
    if item_type == "function_call":
        return {
            "type": "function_call",
            "call_id": str(
                getattr(item, "call_id", None) or getattr(item, "id", None) or ""
            ),
            "name": str(getattr(item, "name", None) or ""),
            "arguments": getattr(item, "arguments", None) or "{}",
        }
    if item_type == "message":
        content = getattr(item, "content", None) or []
        parts: list[dict[str, Any]] = []
        for part in content:
            if isinstance(part, dict):
                parts.append(part)
                continue
            ptype = getattr(part, "type", None)
            text = getattr(part, "text", None)
            if ptype and text is not None:
                parts.append({"type": ptype, "text": text})
        role = getattr(item, "role", None) or "assistant"
        return {"type": "message", "role": role, "content": parts}
    # Best-effort for web_search_call / custom_tool_call / reasoning / etc.
    payload: dict[str, Any] = {"type": item_type}
    for attr in (
        "id",
        "status",
        "action",
        "query",
        "queries",
        "results",
        "summary",
        "content",
        "name",
        "input",
        "output",
        "arguments",
        "call_id",
    ):
        val = getattr(item, attr, None)
        if val is not None:
            payload[attr] = val
    # code / outputs are code_interpreter_call-specific; keep other server
    # tool replay payloads unchanged for id-less turns.
    if item_type == CODE_INTERPRETER_CALL_TYPE:
        for attr in ("code", "outputs"):
            val = getattr(item, attr, None)
            if val is not None:
                payload[attr] = val
    return payload if len(payload) > 1 else {"type": item_type}


def responses_output_to_input_items(response: Any) -> list[dict[str, Any]]:
    """Convert all Responses ``output`` items into replayable ``input`` dicts."""
    items: list[dict[str, Any]] = []
    for item in getattr(response, "output", None) or []:
        converted = responses_output_item_to_input(item)
        if converted:
            items.append(converted)
    return items


def build_live_search_tools(
    live_search: str,
    *,
    allowed_domains: list[str] | None = None,
    excluded_domains: list[str] | None = None,
    allowed_x_handles: list[str] | None = None,
    excluded_x_handles: list[str] | None = None,
    from_date: str | None = None,
    to_date: str | None = None,
) -> list[dict[str, Any]]:
    """Return Responses API server-side search tools for the given mode.

    Optional filters are omitted when empty (backward-compatible default).
    allowed_* wins over excluded_* when both are set (xAI rejects both).
    """
    mode = (live_search or LIVE_SEARCH_OFF).lower().strip()
    tools: list[dict[str, Any]] = []
    if mode in (LIVE_SEARCH_WEB, LIVE_SEARCH_FULL, "web search", "on", "auto"):
        web: dict[str, Any] = {"type": "web_search"}
        allow = [d for d in (allowed_domains or []) if d]
        exclude = [d for d in (excluded_domains or []) if d]
        filters: dict[str, Any] = {}
        if allow:
            if exclude:
                LOGGER.warning(
                    "Both allowed_domains and excluded_domains set; "
                    "using allowed_domains only"
                )
            filters["allowed_domains"] = allow[:SEARCH_DOMAIN_FILTER_MAX]
        elif exclude:
            filters["excluded_domains"] = exclude[:SEARCH_DOMAIN_FILTER_MAX]
        if filters:
            web["filters"] = filters
        tools.append(web)
    if mode in (LIVE_SEARCH_X, LIVE_SEARCH_FULL, "x search", "on", "auto"):
        x_tool: dict[str, Any] = {"type": "x_search"}
        allow_h = [h for h in (allowed_x_handles or []) if h]
        exclude_h = [h for h in (excluded_x_handles or []) if h]
        if allow_h:
            if exclude_h:
                LOGGER.warning(
                    "Both allowed_x_handles and excluded_x_handles set; "
                    "using allowed_x_handles only"
                )
            x_tool["allowed_x_handles"] = allow_h[:SEARCH_X_HANDLE_FILTER_MAX]
        elif exclude_h:
            x_tool["excluded_x_handles"] = exclude_h[:SEARCH_X_HANDLE_FILTER_MAX]
        if from_date:
            x_tool["from_date"] = from_date
        if to_date:
            x_tool["to_date"] = to_date
        tools.append(x_tool)
    return tools


def code_interpreter_tool() -> dict[str, str]:
    """Return the documented Responses API code_interpreter server tool."""
    return {"type": CODE_INTERPRETER_TOOL_TYPE}


def apply_prompt_cache_key(args: dict[str, Any], prompt_cache_key: str | None) -> None:
    """Attach prompt_cache_key via extra_body when a conversation id is present.

    xAI sticky-routes cache hits with prompt_cache_key (or x-grok-conv-id).
    https://docs.x.ai/developers/advanced-api-usage/prompt-caching
    """
    key = (prompt_cache_key or "").strip()
    if not key:
        return
    extra = dict(args.get("extra_body") or {})
    extra["prompt_cache_key"] = key
    args["extra_body"] = extra


def format_citations(citations: Any) -> str:
    """Format citation URLs into a readable footer."""
    if not citations:
        return ""
    urls: list[str] = []
    if isinstance(citations, (list, tuple)):
        for item in citations:
            if isinstance(item, str) and item.startswith("http"):
                urls.append(item)
            elif isinstance(item, dict):
                url = item.get("url") or item.get("uri") or item.get("id")
                if url:
                    urls.append(str(url))
            else:
                url = getattr(item, "url", None) or getattr(item, "uri", None)
                if url:
                    urls.append(str(url))
    elif isinstance(citations, str):
        urls = [citations]
    # Dedupe preserve order
    seen: set[str] = set()
    unique = []
    for u in urls:
        if u not in seen:
            seen.add(u)
            unique.append(u)
    if not unique:
        return ""
    lines = "\n".join(f"- {u}" for u in unique[:12])
    return f"\n\nSources:\n{lines}"


def extract_responses_text(response: Any) -> str:
    """Pull assistant text out of a Responses API payload."""
    # Newer SDKs expose output_text
    text = getattr(response, "output_text", None)
    if text:
        return str(text)

    chunks: list[str] = []
    output = getattr(response, "output", None) or []
    for item in output:
        item_type = getattr(item, "type", None) or (
            item.get("type") if isinstance(item, dict) else None
        )
        if item_type == "message":
            content = getattr(item, "content", None)
            if content is None and isinstance(item, dict):
                content = item.get("content")
            for part in content or []:
                ptype = getattr(part, "type", None) or (
                    part.get("type") if isinstance(part, dict) else None
                )
                if ptype in ("output_text", "text"):
                    value = getattr(part, "text", None)
                    if value is None and isinstance(part, dict):
                        value = part.get("text")
                    if value:
                        chunks.append(str(value))
        elif item_type in ("output_text", "text"):
            value = getattr(item, "text", None)
            if value is None and isinstance(item, dict):
                value = item.get("text")
            if value:
                chunks.append(str(value))
    return "".join(chunks).strip()


def extract_responses_citations(response: Any) -> list[Any]:
    """Best-effort citation extraction from Responses API result."""
    citations = getattr(response, "citations", None)
    if citations:
        return list(citations)
    # Some payloads nest citations under output annotations
    found: list[Any] = []
    output = getattr(response, "output", None) or []
    for item in output:
        content = getattr(item, "content", None)
        if content is None and isinstance(item, dict):
            content = item.get("content")
        for part in content or []:
            anns = getattr(part, "annotations", None)
            if anns is None and isinstance(part, dict):
                anns = part.get("annotations")
            for ann in anns or []:
                url = getattr(ann, "url", None)
                if url is None and isinstance(ann, dict):
                    url = ann.get("url")
                if url:
                    found.append(url)
    return found


def extract_cached_tokens(response: Any) -> int:
    """Return cached prompt tokens from chat or Responses usage, else 0.

    Chat Completions: usage.prompt_tokens_details.cached_tokens
    Responses API: usage.input_tokens_details.cached_tokens
    """
    usage = getattr(response, "usage", None)
    if not usage:
        return 0
    for details_attr in ("prompt_tokens_details", "input_tokens_details"):
        details = getattr(usage, details_attr, None)
        if details is None and isinstance(usage, dict):
            details = usage.get(details_attr)
        if details is None:
            continue
        cached = getattr(details, "cached_tokens", None)
        if cached is None and isinstance(details, dict):
            cached = details.get("cached_tokens")
        if cached is not None:
            return max(int(cached or 0), 0)
    return 0


def extract_usage(response: Any) -> tuple[int, int, int]:
    """Return (prompt_tokens, completion_tokens, cached_tokens)."""
    usage = getattr(response, "usage", None)
    if not usage:
        return 0, 0, 0
    prompt = getattr(usage, "prompt_tokens", None)
    if prompt is None:
        prompt = getattr(usage, "input_tokens", 0) or 0
    completion = getattr(usage, "completion_tokens", None)
    if completion is None:
        completion = getattr(usage, "output_tokens", 0) or 0
    return int(prompt or 0), int(completion or 0), extract_cached_tokens(response)


def _usage_mapping(response: Any) -> Any:
    """Return the usage object/dict from a Responses or Chat payload."""
    return getattr(response, "usage", None)


def extract_server_side_tool_usage(response: Any) -> dict[str, int]:
    """Return successful server-side tool counts (billing categories).

    Prefers ``response.server_side_tool_usage`` (xAI SDK), then
    ``usage.server_side_tool_usage`` / ``usage.server_side_tool_usage_details``.
    """
    candidates: list[Any] = [
        getattr(response, "server_side_tool_usage", None),
    ]
    usage = _usage_mapping(response)
    if usage is not None:
        for attr in (
            "server_side_tool_usage",
            "server_side_tool_usage_details",
        ):
            candidates.append(getattr(usage, attr, None))
            if isinstance(usage, dict):
                candidates.append(usage.get(attr))
    for raw in candidates:
        if not isinstance(raw, dict) or not raw:
            continue
        out: dict[str, int] = {}
        for key, value in raw.items():
            try:
                out[str(key)] = int(value or 0)
            except (TypeError, ValueError):
                continue
        if out:
            return out
    return {}


def extract_code_execution_call_count(response: Any) -> int:
    """Count successful code-execution server tool calls for billing."""
    usage_map = extract_server_side_tool_usage(response)
    for key in (
        SERVER_SIDE_TOOL_CODE_EXECUTION,
        "code_execution",
        "code_interpreter",
        "code_interpreter_calls",
    ):
        if key in usage_map:
            return max(int(usage_map[key]), 0)
    # Fall back: xAI bills successful calls only — count completed items.
    count = 0
    for item in getattr(response, "output", None) or []:
        if isinstance(item, dict):
            item_type = item.get("type")
            status = item.get("status")
        else:
            item_type = getattr(item, "type", None)
            status = getattr(item, "status", None)
        if item_type == CODE_INTERPRETER_CALL_TYPE and status == "completed":
            count += 1
    return count


def extract_usage_cost_usd(response: Any) -> float | None:
    """Return provider ``cost_in_usd_ticks`` converted to USD, if present."""
    usage = _usage_mapping(response)
    if usage is None:
        return None
    ticks = getattr(usage, "cost_in_usd_ticks", None)
    if ticks is None and isinstance(usage, dict):
        ticks = usage.get("cost_in_usd_ticks")
    if ticks is None:
        return None
    try:
        return float(ticks) / COST_USD_TICKS_PER_DOLLAR
    except (TypeError, ValueError):
        return None


def estimate_code_interpreter_cost_usd(response: Any) -> float:
    """Estimate code-execution tool fees ($5 / 1k successful calls)."""
    return extract_code_execution_call_count(response) * CODE_INTERPRETER_USD_PER_CALL


def extract_code_interpreter_outputs(response: Any) -> list[dict[str, Any]]:
    """Return ``code_interpreter_call`` items (code + outputs when included)."""
    found: list[dict[str, Any]] = []
    for item in getattr(response, "output", None) or []:
        converted = responses_output_item_to_input(item)
        if not converted or converted.get("type") != CODE_INTERPRETER_CALL_TYPE:
            continue
        found.append(converted)
    return found


def format_code_interpreter_output_text(response: Any) -> str:
    """Build a compact readable summary of code_interpreter stdout/logs.

    Used when the model returns little/no assistant text but the include
    ``code_interpreter_call.outputs`` payload has logs.
    """
    blocks: list[str] = []
    for call in extract_code_interpreter_outputs(response):
        code = call.get("code")
        logs_parts: list[str] = []
        for out in call.get("outputs") or []:
            if isinstance(out, dict):
                otype = out.get("type")
                if otype == "logs" or "logs" in out:
                    raw_logs = out.get("logs")
                    if isinstance(raw_logs, str):
                        try:
                            parsed = json.loads(raw_logs)
                        except (TypeError, ValueError):
                            parsed = None
                        if isinstance(parsed, dict):
                            stdout = str(parsed.get("stdout") or "").strip()
                            stderr = str(parsed.get("stderr") or "").strip()
                            if stdout:
                                logs_parts.append(stdout)
                            if stderr:
                                logs_parts.append(f"[stderr]\n{stderr}")
                        elif raw_logs.strip():
                            logs_parts.append(raw_logs.strip())
                    elif raw_logs:
                        logs_parts.append(str(raw_logs).strip())
                elif otype == "image":
                    url = out.get("url")
                    if url:
                        logs_parts.append(f"[image] {url}")
            else:
                text = getattr(out, "logs", None) or getattr(out, "text", None)
                if text:
                    logs_parts.append(str(text).strip())
        body = "\n".join(part for part in logs_parts if part).strip()
        if not body and not code:
            continue
        chunk = "Code execution result:"
        if code:
            chunk += f"\n```\n{str(code).strip()}\n```"
        if body:
            chunk += f"\n{body}"
        blocks.append(chunk)
    return "\n\n".join(blocks).strip()


# Families documented to accept reasoning_effort (Chat Completions) or
# reasoning.effort (Responses). Keep extendable when new families ship.
#
# Sources (checked for #42 / PR #44 review):
# - https://docs.x.ai/developers/model-capabilities/text/reasoning
#   documents effort for grok-4.5 / 4.6 / 4.7 and grok-4.20-multi-agent
#   (agent-count semantics for multi-agent)
# - https://docs.x.ai/developers/models/grok-4.3
#   (efforts: none/low/medium/high/xhigh; alias grok-4.3-latest)
# - https://docs.x.ai/developers/models/grok-4.5
#   (alias grok-4.5-latest, grok-build-latest)
# - https://docs.x.ai/developers/models/grok-4.6
# - https://docs.x.ai/developers/models/grok-4.7
#
# Conservative omit (Reasoning: Yes but no documented effort list, or
# undocumented): grok-4.20-*-reasoning, grok-build-0.1, bare grok-4 / grok-3*,
# retired *-fast-reasoning ids, and unknown future ids until listed here.
# ``*-non-reasoning*`` always excluded (xAI 400).
#
# Prefix match is exact or ``prefix-`` (not bare startswith) so ``grok-4.30``
# does not match ``grok-4.3``.
_REASONING_EFFORT_ID_PREFIXES: tuple[str, ...] = (
    "grok-4.3",
    "grok-4.5",
    "grok-4.6",
    "grok-4.7",
    "grok-build-latest",
)


def _supports_reasoning_effort(model: str) -> bool:
    """True when the model id is documented to accept a reasoning effort param.

    Allow-listed families and ``*multi-agent*`` ids return True.
    ``*-non-reasoning*`` and everything else (including ``*-reasoning`` tags
    without a documented effort list) return False.
    """
    name = (model or "").strip().lower()
    if not name:
        return False
    if "non-reasoning" in name:
        return False
    # Multi-agent: reasoning.effort selects agent count (documented).
    if "multi-agent" in name:
        return True
    for prefix in _REASONING_EFFORT_ID_PREFIXES:
        if name == prefix or name.startswith(f"{prefix}-"):
            return True
    return False


def _should_send_reasoning_effort(model: str, reasoning_effort: str | None) -> bool:
    """True when an explicit effort should be attached to the request.

    Provider default is represented by unset / ``none`` (any case) and is
    never sent. Only low/medium/high (etc.) on a supported model are sent.
    """
    if reasoning_effort is None:
        return False
    effort = str(reasoning_effort).strip().lower()
    if not effort or effort == "none":
        return False
    return _supports_reasoning_effort(model)



def _chat_completion_args(
    *,
    model: str,
    messages: list[dict[str, Any]],
    max_tokens: int | None = None,
    temperature: float | None = None,
    top_p: float | None = None,
    tools: list[dict[str, Any]] | None = None,
    tool_choice: str | None = None,
    reasoning_effort: str | None = None,
    user: str | None = None,
    response_format: dict[str, Any] | None = None,
    prompt_cache_key: str | None = None,
    stream: bool = False,
) -> dict[str, Any]:
    """Build kwargs for ``chat.completions.create`` (stream or not)."""
    args: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "stream": stream,
    }
    if max_tokens is not None:
        args["max_tokens"] = max_tokens
    if temperature is not None:
        args["temperature"] = temperature
    if top_p is not None:
        args["top_p"] = top_p
    if user:
        args["user"] = user
    if tools:
        args["tools"] = tools
        args["tool_choice"] = tool_choice or "auto"
    if response_format is not None:
        args["response_format"] = response_format
    if _should_send_reasoning_effort(model, reasoning_effort):
        args["reasoning_effort"] = str(reasoning_effort).strip().lower()
    # Prefer explicit prompt_cache_key; fall back to user (= HA conversation_id)
    apply_prompt_cache_key(args, prompt_cache_key or user)
    if stream:
        # Ask for a usage object on the final chunk (OpenAI-compatible).
        args["stream_options"] = {"include_usage": True}
    return args


async def async_chat_completion(
    client: openai.AsyncClient,
    *,
    model: str,
    messages: list[dict[str, Any]],
    max_tokens: int | None = None,
    temperature: float | None = None,
    top_p: float | None = None,
    tools: list[dict[str, Any]] | None = None,
    tool_choice: str | None = None,
    reasoning_effort: str | None = None,
    user: str | None = None,
    response_format: dict[str, Any] | None = None,
    prompt_cache_key: str | None = None,
) -> Any:
    """Call chat.completions.create with optional reasoning_effort / response_format."""
    args = _chat_completion_args(
        model=model,
        messages=messages,
        max_tokens=max_tokens,
        temperature=temperature,
        top_p=top_p,
        tools=tools,
        tool_choice=tool_choice,
        reasoning_effort=reasoning_effort,
        user=user,
        response_format=response_format,
        prompt_cache_key=prompt_cache_key,
        stream=False,
    )
    LOGGER.debug(
        "chat.completions.create model=%s tools=%s response_format=%s cache_key=%s",
        model,
        bool(tools),
        bool(response_format),
        bool(prompt_cache_key or user),
    )
    return await client.chat.completions.create(**args)


async def async_chat_completion_stream(
    client: openai.AsyncClient,
    *,
    model: str,
    messages: list[dict[str, Any]],
    max_tokens: int | None = None,
    temperature: float | None = None,
    top_p: float | None = None,
    tools: list[dict[str, Any]] | None = None,
    tool_choice: str | None = None,
    reasoning_effort: str | None = None,
    user: str | None = None,
    response_format: dict[str, Any] | None = None,
    prompt_cache_key: str | None = None,
) -> Any:
    """Call chat.completions.create with ``stream=True``.

    Returns the async iterator of ``ChatCompletionChunk`` objects. Usage is
    requested via ``stream_options.include_usage`` when the provider supports
    it (final chunk may carry ``usage`` with no choices).
    """
    args = _chat_completion_args(
        model=model,
        messages=messages,
        max_tokens=max_tokens,
        temperature=temperature,
        top_p=top_p,
        tools=tools,
        tool_choice=tool_choice,
        reasoning_effort=reasoning_effort,
        user=user,
        response_format=response_format,
        prompt_cache_key=prompt_cache_key,
        stream=True,
    )
    LOGGER.debug(
        "chat.completions.create(stream) model=%s tools=%s response_format=%s cache_key=%s",
        model,
        bool(tools),
        bool(response_format),
        bool(prompt_cache_key or user),
    )
    return await client.chat.completions.create(**args)


def _responses_create_args(
    *,
    model: str,
    input_items: list[dict[str, Any]],
    instructions: str | None = None,
    max_tokens: int | None = None,
    temperature: float | None = None,
    top_p: float | None = None,
    tools: list[dict[str, Any]] | None = None,
    reasoning_effort: str | None = None,
    prompt_cache_key: str | None = None,
    previous_response_id: str | None = None,
    text: dict[str, Any] | None = None,
    include: list[str] | None = None,
    store: bool | None = None,
) -> dict[str, Any]:
    """Build kwargs for ``client.responses.create``."""
    args: dict[str, Any] = {
        "model": model,
        "input": input_items,
    }
    if instructions:
        args["instructions"] = instructions
    if max_tokens is not None:
        args["max_output_tokens"] = max_tokens
    if temperature is not None:
        args["temperature"] = temperature
    if top_p is not None:
        args["top_p"] = top_p
    if tools:
        args["tools"] = tools
    if previous_response_id:
        args["previous_response_id"] = previous_response_id
    if text:
        args["text"] = text
    if include:
        args["include"] = list(include)
    # Only set when explicitly requested (opt-in response memory → store=true).
    if store is not None:
        args["store"] = bool(store)
    if _should_send_reasoning_effort(model, reasoning_effort):
        args["reasoning"] = {
            "effort": str(reasoning_effort).strip().lower(),
        }
    apply_prompt_cache_key(args, prompt_cache_key)
    return args


async def async_responses_create(
    client: openai.AsyncClient,
    *,
    model: str,
    input_items: list[dict[str, Any]],
    instructions: str | None = None,
    max_tokens: int | None = None,
    temperature: float | None = None,
    top_p: float | None = None,
    tools: list[dict[str, Any]] | None = None,
    reasoning_effort: str | None = None,
    prompt_cache_key: str | None = None,
    previous_response_id: str | None = None,
    text: dict[str, Any] | None = None,
    include: list[str] | None = None,
    store: bool | None = None,
) -> Any:
    """Call ``responses.create`` and return the raw response object."""
    args = _responses_create_args(
        model=model,
        input_items=input_items,
        instructions=instructions,
        max_tokens=max_tokens,
        temperature=temperature,
        top_p=top_p,
        tools=tools,
        reasoning_effort=reasoning_effort,
        prompt_cache_key=prompt_cache_key,
        previous_response_id=previous_response_id,
        text=text,
        include=include,
        store=store,
    )
    LOGGER.debug(
        "responses.create model=%s tools=%s prev=%s store=%s cache_key=%s",
        model,
        [t.get("type") or t.get("name") for t in (tools or [])],
        bool(previous_response_id),
        store,
        bool(prompt_cache_key),
    )
    return await client.responses.create(**args)


async def async_responses_completion(
    client: openai.AsyncClient,
    *,
    model: str,
    messages: list[dict[str, Any]],
    system_prompt: str | None = None,
    max_tokens: int | None = None,
    temperature: float | None = None,
    top_p: float | None = None,
    live_search: str = LIVE_SEARCH_OFF,
    show_citations: bool = True,
    reasoning_effort: str | None = None,
    prompt_cache_key: str | None = None,
    allowed_domains: list[str] | None = None,
    excluded_domains: list[str] | None = None,
    allowed_x_handles: list[str] | None = None,
    excluded_x_handles: list[str] | None = None,
    from_date: str | None = None,
    to_date: str | None = None,
) -> tuple[str, int, int, int]:
    """Call Responses API (live web/X search).

    Returns ``(text, prompt_tokens, completion_tokens, cached_tokens)``.
    """
    tools = build_live_search_tools(
        live_search,
        allowed_domains=allowed_domains,
        excluded_domains=excluded_domains,
        allowed_x_handles=allowed_x_handles,
        excluded_x_handles=excluded_x_handles,
        from_date=from_date,
        to_date=to_date,
    )
    input_items, instructions = chat_messages_to_responses_input(
        messages, system_prompt=system_prompt
    )

    try:
        response = await async_responses_create(
            client,
            model=model,
            input_items=input_items,
            instructions=instructions,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            tools=tools or None,
            reasoning_effort=reasoning_effort,
            prompt_cache_key=prompt_cache_key,
        )
    except Exception as err:  # noqa: BLE001 - surface as OpenAIError-compatible
        LOGGER.warning(
            "Responses API failed (%s); caller may fall back",
            exception_log_meta(err),
        )
        LOGGER.debug("Responses API failed detail: %s", err)
        raise

    text = extract_responses_text(response)
    if show_citations:
        text = text + format_citations(extract_responses_citations(response))
    p_tok, c_tok, cached_tok = extract_usage(response)
    return text, p_tok, c_tok, cached_tok


# Also expand search heuristics for "near me" / local business
def looks_like_search_query(text: str) -> bool:
    """Allow-list heuristic: user clearly wants fresh/web/X info."""
    t = (text or "").lower()
    keywords = (
        "latest",
        "news",
        "headline",
        "today",
        "tonight",
        "tomorrow",
        "right now",
        "current",
        "score",
        "final score",
        "stock",
        "price of",
        "weather",
        "forecast",
        "who won",
        "who is winning",
        "final score",
        "box score",
        "standings",
        "trending",
        "on x",
        "on twitter",
        "search the web",
        "look up",
        "google",
        "what happened",
        "who is playing",
        "near me",
        "nearest",
        "closest",
        "open now",
        "around here",
        "in my area",
        "nearby",
    )
    return any(k in t for k in keywords)


def looks_like_non_search_query(text: str) -> bool:
    """Deny-list for pipeline mode: greetings, jokes, timers, recipes, devices.

    In pipeline mode HA already handled device intents before Grok runs, so
    anything that still reaches Grok usually wants fresh data — except these.
    """
    t = (text or "").strip().lower()
    if not t:
        return True

    if t in ("hi", "hey", "hello", "thanks", "thank you", "bye", "goodbye"):
        return True

    greeting_prefixes = (
        "hello",
        "hi ",
        "hi,",
        "hey ",
        "hey,",
        "good morning",
        "good night",
        "good afternoon",
        "good evening",
        "thanks",
        "thank you",
        "bye",
        "goodbye",
        "how are you",
        "what's up",
        "whats up",
    )
    if any(t.startswith(p) for p in greeting_prefixes):
        return True

    device_prefixes = (
        "turn ",
        "set ",
        "play ",
        "lock ",
        "unlock ",
        "pause ",
        "stop ",
        "open ",
        "close ",
        "switch ",
        "dim ",
        "brighten ",
        "activate ",
        "deactivate ",
        "toggle ",
    )
    if any(t.startswith(p) for p in device_prefixes):
        return True
    if any(
        p in t
        for p in ("lights on", "lights off", "light on", "light off")
    ):
        return True

    non_search_phrases = (
        "tell me a joke",
        "say a joke",
        "make me laugh",
        "set a timer",
        "start a timer",
        "timer for",
        "remind me",
        "set an alarm",
        "wake me",
        "recipe for",
        "how to cook",
        "how do i cook",
        "how do i make",
        "ingredients for",
    )
    return any(p in t for p in non_search_phrases)


def should_use_live_search(
    text: str, *, interaction_mode: str, live_search: str
) -> bool:
    """Decide whether to run the Responses live-search pass.

    - chat_only: always search when live search is enabled (current behavior)
    - pipeline: allow-list fast True; deny-list False; default True (#30)
    - tools: keep the stricter allow-list only
    """
    if not live_search or live_search == LIVE_SEARCH_OFF:
        return False
    if interaction_mode == "chat_only":
        return True
    if looks_like_search_query(text):
        return True
    if interaction_mode == "pipeline":
        return not looks_like_non_search_query(text)
    return False


def looks_like_simple_query(text: str) -> bool:
    """Heuristic for auto-routing to a fast model."""
    t = (text or "").strip()
    if len(t) > 160:
        return False
    simple_starts = (
        "turn ",
        "switch ",
        "set ",
        "open ",
        "close ",
        "lock ",
        "unlock ",
        "play ",
        "pause ",
        "stop ",
        "what's the",
        "what is the",
        "is the ",
        "are the ",
        "how warm",
        "how cold",
        "temperature",
        "lights",
        "good morning",
        "good night",
        "hello",
        "hi ",
        "thanks",
        "thank you",
    )
    lower = t.lower()
    if any(lower.startswith(s) for s in simple_starts):
        return True
    # Short yes/no or single command
    return len(t.split()) <= 8 and "?" not in t[20:]
