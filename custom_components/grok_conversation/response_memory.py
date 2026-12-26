"""In-memory previous_response_id store for opt-in Responses conversation memory.

When enabled, Assist can chain Responses turns with ``previous_response_id``
and ``store=true`` so only the new input is sent. xAI retains stored
responses for 30 days (docs.grok.com Generate text / Responses API).
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from typing import Any


# Match xAI server retention (30 days). Local entries also die on HA restart.
RESPONSE_MEMORY_TTL_SECONDS = 30 * 24 * 60 * 60


@dataclass
class _Entry:
    response_id: str
    fingerprint: str
    expires_at: float


class ResponseMemoryStore:
    """Per-config-entry map of HA conversation_id → last Responses id."""

    def __init__(self, ttl_seconds: float = RESPONSE_MEMORY_TTL_SECONDS) -> None:
        self._ttl = float(ttl_seconds)
        self._by_conversation: dict[str, _Entry] = {}

    def get(self, conversation_id: str, fingerprint: str) -> str | None:
        """Return a non-expired id when the fingerprint still matches."""
        key = (conversation_id or "").strip()
        if not key:
            return None
        entry = self._by_conversation.get(key)
        if entry is None:
            return None
        if entry.expires_at <= time.time():
            self._by_conversation.pop(key, None)
            return None
        if entry.fingerprint != fingerprint:
            self._by_conversation.pop(key, None)
            return None
        return entry.response_id

    def put(self, conversation_id: str, response_id: str, fingerprint: str) -> None:
        """Store a response id for the conversation."""
        key = (conversation_id or "").strip()
        rid = (response_id or "").strip()
        if not key or not rid:
            return
        self._by_conversation[key] = _Entry(
            response_id=rid,
            fingerprint=fingerprint,
            expires_at=time.time() + self._ttl,
        )

    def clear(self, conversation_id: str) -> None:
        """Drop the stored id for one conversation."""
        key = (conversation_id or "").strip()
        if key:
            self._by_conversation.pop(key, None)

    def clear_all(self) -> None:
        """Drop every stored id (e.g. on entry reload)."""
        self._by_conversation.clear()


def responses_memory_fingerprint(
    instructions: str | None,
    tools: list[dict[str, Any]] | None,
) -> str:
    """Hash system instructions + tool names/types for invalidation."""
    tool_sig: list[dict[str, str | None]] = []
    for tool in tools or []:
        if not isinstance(tool, dict):
            continue
        tool_sig.append(
            {
                "type": tool.get("type"),
                "name": tool.get("name"),
            }
        )
    tool_sig.sort(key=lambda t: (str(t.get("type") or ""), str(t.get("name") or "")))
    payload = {
        "instructions": instructions or "",
        "tools": tool_sig,
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"))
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
