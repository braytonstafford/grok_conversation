"""In-memory previous_response_id store for opt-in Responses conversation memory.

When enabled, Assist can chain Responses turns with ``previous_response_id``
and ``store=true`` so only the new input is sent. xAI retains stored
responses for 30 days (docs.grok.com Generate text / Responses API).

Fingerprints are built from the integration's raw configuration inputs (prompt
template, model, tool schemas, mode flags) — never from rendered system text —
so volatile time/home/search context cannot reset the chain (#85).
"""

from __future__ import annotations

import hashlib
import json
import time
from collections import OrderedDict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any


# Match xAI server retention (30 days). Local entries also die on HA restart.
RESPONSE_MEMORY_TTL_SECONDS = 30 * 24 * 60 * 60
# Cap concurrent conversations remembered per config entry (LRU eviction).
RESPONSE_MEMORY_MAX_ENTRIES = 500


@dataclass
class _Entry:
    response_id: str
    fingerprint: str
    expires_at: float
    # True when the stored turn uploaded Files API documents that cleanup deletes.
    had_documents: bool = False


def memory_store_key(subentry_id: str | None, conversation_id: str) -> str:
    """Build a store key scoped to subentry + conversation."""
    conv = (conversation_id or "").strip()
    if not conv:
        return ""
    sub = (subentry_id or "").strip() or "_"
    return f"{sub}:{conv}"


class ResponseMemoryStore:
    """Per-config-entry LRU map of (subentry, conversation) → last Responses id."""

    def __init__(
        self,
        ttl_seconds: float = RESPONSE_MEMORY_TTL_SECONDS,
        max_entries: int = RESPONSE_MEMORY_MAX_ENTRIES,
    ) -> None:
        self._ttl = float(ttl_seconds)
        self._max_entries = max(1, int(max_entries))
        self._by_key: OrderedDict[str, _Entry] = OrderedDict()

    def __len__(self) -> int:
        return len(self._by_key)

    def __bool__(self) -> bool:
        # Avoid becoming falsy when empty (``__len__`` would make ``if store`` fail).
        return True

    def _sweep_expired(self, now: float | None = None) -> None:
        """Drop expired entries (called on put)."""
        deadline = time.time() if now is None else now
        stale = [
            key
            for key, entry in self._by_key.items()
            if entry.expires_at <= deadline
        ]
        for key in stale:
            self._by_key.pop(key, None)

    def _evict_lru(self) -> None:
        """Evict oldest entries until at or under the cap."""
        while len(self._by_key) > self._max_entries:
            self._by_key.popitem(last=False)

    def get(
        self,
        conversation_id: str,
        fingerprint: str,
        *,
        subentry_id: str | None = None,
    ) -> str | None:
        """Return a non-expired, chainable id when the fingerprint still matches.

        Returns ``None`` (and clears) when the fingerprint differs, the entry
        expired, or the prior turn uploaded documents that cleanup deletes.
        """
        key = memory_store_key(subentry_id, conversation_id)
        if not key:
            return None
        entry = self._by_key.get(key)
        if entry is None:
            return None
        if entry.expires_at <= time.time():
            self._by_key.pop(key, None)
            return None
        if entry.fingerprint != fingerprint:
            self._by_key.pop(key, None)
            return None
        if entry.had_documents:
            # Stored context may reference Files API ids deleted after the turn.
            self._by_key.pop(key, None)
            return None
        # LRU touch
        self._by_key.move_to_end(key)
        return entry.response_id

    def put(
        self,
        conversation_id: str,
        response_id: str,
        fingerprint: str,
        *,
        subentry_id: str | None = None,
        had_documents: bool = False,
    ) -> None:
        """Store a response id for the conversation (sweeps expired + LRU)."""
        key = memory_store_key(subentry_id, conversation_id)
        rid = (response_id or "").strip()
        if not key or not rid:
            return
        now = time.time()
        self._sweep_expired(now)
        if key in self._by_key:
            self._by_key.pop(key, None)
        self._by_key[key] = _Entry(
            response_id=rid,
            fingerprint=fingerprint,
            expires_at=now + self._ttl,
            had_documents=bool(had_documents),
        )
        self._by_key.move_to_end(key)
        self._evict_lru()

    def clear(
        self,
        conversation_id: str,
        *,
        subentry_id: str | None = None,
    ) -> None:
        """Drop the stored id for one conversation under a subentry."""
        key = memory_store_key(subentry_id, conversation_id)
        if key:
            self._by_key.pop(key, None)

    def clear_all(self) -> None:
        """Drop every stored id (e.g. on entry reload)."""
        self._by_key.clear()


# Prefixed onto chained-turn system input items. xAI stores each previous
# input with the conversation, so these updates accumulate server-side —
# the model should prefer the latest values (see README).
_VOLATILE_CHAIN_PREAMBLE = (
    "Updated volatile context (use these values; they supersede any earlier "
    "home/time/date or pre-search brief context still present in this "
    "conversation):"
)


def flatten_generated_value(value: Any) -> str:
    """Collapse whitespace so generated context values stay single-line.

    Multiline person/weather attribute values would otherwise break the
    structured volatile payload. User Jinja prompts that render ``now()`` or
    live sensor states remain part of the configured prompt fingerprint and
    can reset the chain — see README.
    """
    return " ".join(str(value).split())


def render_ha_style_date_time_line(now: Any) -> str:
    """Match ``homeassistant.helpers.llm.DATE_TIME_PROMPT`` rendered shape."""
    return (
        f"Current time is {now.strftime('%H:%M:%S')}. "
        f"Today's date is {now.strftime('%Y-%m-%d')}."
    )


def format_volatile_chain_payload(parts: Sequence[str | None]) -> str | None:
    """Build the system-input body for a chained volatile-context update."""
    cleaned = [str(part).strip() for part in parts if part and str(part).strip()]
    if not cleaned:
        return None
    body = "\n".join(cleaned)
    return f"{_VOLATILE_CHAIN_PREAMBLE}\n{body}"


def labeled_volatile_section(label: str, body: str | None) -> str | None:
    """Prefix a chained-turn section so updates stay distinguishable."""
    if not body or not str(body).strip():
        return None
    return f"{label}\n{str(body).strip()}"


def volatile_context_input_item(payload: str) -> dict[str, str]:
    """Build a Responses ``input`` system message for chained volatile context."""
    return {"role": "system", "content": payload}


def normalize_llm_api_ids(value: Any) -> list[str]:
    """Normalize CONF_LLM_HASS_API to a sorted list of API id strings."""
    if value is None:
        return []
    if isinstance(value, str):
        text = value.strip()
        return [text] if text else []
    if isinstance(value, Iterable) and not isinstance(value, (bytes, bytearray)):
        return sorted({str(item).strip() for item in value if str(item).strip()})
    text = str(value).strip()
    return [text] if text else []


def stable_exposed_entities_signature(
    exposed_entities: dict[str, Any] | None,
) -> list[dict[str, str]]:
    """Build a sorted entity_id + names (+ areas) signature without states.

    Accepts either HA shape:

    * 2026.7 ``helpers.llm._get_exposed_entities`` — bucketed
      ``{"entities": {...}, "script": {...}, "calendar": {...}}``
    * 2026.12+ ``components.homeassistant.llm.async_get_exposed_entities`` —
      flat ``{entity_id: {names, domain, areas}}`` (calendars/scripts omitted)
    """
    if not exposed_entities:
        return []
    rows: list[dict[str, str]] = []
    # Prefer the classic bucketed shape when any known bucket key is present.
    if any(key in exposed_entities for key in ("entities", "script", "calendar")):
        items: list[tuple[Any, Any]] = []
        for bucket in ("entities", "script", "calendar"):
            bucket_value = exposed_entities.get(bucket) or {}
            if not isinstance(bucket_value, dict):
                raise TypeError(
                    f"exposure bucket {bucket!r} must be a dict, got "
                    f"{type(bucket_value).__name__}"
                )
            items.extend(bucket_value.items())
    else:
        items = list(exposed_entities.items())
    for entity_id, info in items:
        if not isinstance(info, dict):
            # Partially malformed maps must fail closed (same as a missing
            # helper): never silently drop invalid entries and fingerprint
            # only the valid ones — that missed real exposure removals (#100).
            raise TypeError(
                f"exposure entry for {entity_id!r} must be a dict, got "
                f"{type(info).__name__}"
            )
        rows.append(
            {
                "entity_id": str(entity_id),
                "names": str(info.get("names") or ""),
                "areas": str(info.get("areas") or ""),
            }
        )
    rows.sort(key=lambda row: row["entity_id"])
    return rows


def _tool_signature(tools: list[dict[str, Any]] | None) -> list[Any]:
    """Stable, sorted tool specs for fingerprinting."""
    tool_sig: list[Any] = []
    for tool in tools or []:
        if isinstance(tool, dict):
            tool_sig.append(tool)
        else:
            tool_sig.append(str(tool))
    tool_sig.sort(
        key=lambda t: (
            str((t or {}).get("type") if isinstance(t, dict) else ""),
            str((t or {}).get("name") if isinstance(t, dict) else ""),
            json.dumps(t, sort_keys=True, default=str),
        )
    )
    return tool_sig


def responses_memory_fingerprint(
    *,
    model: str | None = None,
    configured_prompt: str | None = None,
    tools: list[dict[str, Any]] | None = None,
    home_context_enabled: bool = False,
    llm_api_ids: Sequence[str] | None = None,
    interaction_mode: str | None = None,
    location_context: str | None = None,
    voice_optimized: bool | None = None,
    send_user_name: bool | None = None,
    exposed_entities: Sequence[dict[str, str]] | None = None,
    extra_system_prompt: str | None = None,
) -> str:
    """Hash raw configuration inputs that should invalidate the memory chain.

    Does **not** hash rendered system instructions or live entity states.
    Exposed entity ids/names (not states), the raw configured prompt template,
    and the caller ``extra_system_prompt`` are included so exposure or
    restriction changes start a new chain. Volatile home/time/date, rendered
    Jinja output, and the current HA API prompt are delivered separately as a
    system input item on chained turns.
    """
    payload: dict[str, Any] = {
        "model": (model or "").strip(),
        "configured_prompt": configured_prompt if configured_prompt is not None else "",
        "tools": _tool_signature(tools),
        "home_context": bool(home_context_enabled),
        "llm_api_ids": sorted(llm_api_ids) if llm_api_ids is not None else [],
        "interaction_mode": (interaction_mode or "").strip(),
        "location_context": (location_context or "").strip(),
        "voice_optimized": bool(voice_optimized) if voice_optimized is not None else None,
        "send_user_name": bool(send_user_name) if send_user_name is not None else None,
        "exposed_entities": list(exposed_entities) if exposed_entities is not None else [],
        "extra_system_prompt": (
            extra_system_prompt if extra_system_prompt is not None else ""
        ),
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def latest_user_responses_input(
    input_items: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Return only the last user message for a previous_response_id follow-up."""
    for item in reversed(input_items):
        if not isinstance(item, dict):
            continue
        role = item.get("role")
        itype = item.get("type")
        if role == "user":
            return [item]
        if itype == "message" and role == "user":
            return [item]
    return list(input_items[-1:]) if input_items else []


def is_previous_response_rejected(err: BaseException) -> bool:
    """True when the provider rejected previous_response_id (expired / missing)."""
    status = getattr(err, "status_code", None)
    if status is None:
        status = getattr(err, "status", None)
    code = ""
    body = getattr(err, "body", None)
    if isinstance(body, dict):
        err_obj = body.get("error")
        if isinstance(err_obj, dict):
            code = str(err_obj.get("code") or "")
        elif body.get("code"):
            code = str(body.get("code") or "")
    msg = str(err).lower()
    code_l = code.lower()
    if "previous_response_not_found" in msg or code_l == "previous_response_not_found":
        return True
    if "previous_response" in msg and ("not found" in msg or "invalid" in msg):
        return True
    if status in (400, 404) and (
        "previous_response" in msg or "previous_response" in code_l
    ):
        return True
    return False
