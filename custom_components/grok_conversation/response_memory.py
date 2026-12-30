"""In-memory previous_response_id store for opt-in Responses conversation memory.

When enabled, Assist can chain Responses turns with ``previous_response_id``
and ``store=true`` so only the new input is sent. xAI retains stored
responses for 30 days (docs.grok.com Generate text / Responses API).
"""

from __future__ import annotations

import hashlib
import json
import time
from collections import OrderedDict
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


# Lines injected by home context (conversation._build_factual_context). These
# change every minute / when presence or weather updates and must not break
# previous_response_id chaining (#85).
_VOLATILE_HOME_CONTEXT_PREFIXES = (
    "Current local time:",
    "Person presence:",
    "Weather entity ",
)


def strip_volatile_home_context(instructions: str | None) -> str:
    """Remove time / presence / weather lines from instructions.

    Used so the response-memory fingerprint ignores volatile home context while
    the live request can still send the current values to the model.
    """
    if not instructions:
        return ""
    kept: list[str] = []
    for line in instructions.splitlines():
        stripped = line.strip()
        if any(stripped.startswith(prefix) for prefix in _VOLATILE_HOME_CONTEXT_PREFIXES):
            continue
        kept.append(line)
    text = "\n".join(kept)
    while "\n\n\n" in text:
        text = text.replace("\n\n\n", "\n\n")
    return text.strip()


def responses_memory_fingerprint(
    instructions: str | None,
    tools: list[dict[str, Any]] | None,
    *,
    model: str | None = None,
) -> str:
    """Hash model + stable instructions + full tool specs for invalidation.

    Volatile home-context lines (local time, person presence, weather) are
    excluded so minute-to-minute or presence changes do not clear the chain.
    """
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
    payload = {
        "model": (model or "").strip(),
        "instructions": strip_volatile_home_context(instructions),
        "tools": tool_sig,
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
