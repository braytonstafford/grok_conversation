"""In-memory previous_response_id store for opt-in Responses conversation memory.

When enabled, Assist can chain Responses turns with ``previous_response_id``
and ``store=true`` so only the new input is sent. xAI retains stored
responses for 30 days (docs.grok.com Generate text / Responses API).
"""

from __future__ import annotations

import hashlib
import json
import re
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


# Integration-controlled markers for generated volatile blocks (#85).
# Never strip user text by free-text prefix — only exact marked segments
# and HA's known DATE_TIME_PROMPT rendered line.
VOLATILE_CONTEXT_START = "<<<grok_volatile_context>>>"
VOLATILE_CONTEXT_END = "<<<end_grok_volatile_context>>>"
PRESEARCH_BRIEF_START = "<<<grok_presearch_brief>>>"
PRESEARCH_BRIEF_END = "<<<end_grok_presearch_brief>>>"

# homeassistant.helpers.llm.DATE_TIME_PROMPT expands to this exact shape
# (second-resolution time + ISO date). Matched as a full line only.
_HA_DATE_TIME_LINE_RE = re.compile(
    r"^Current time is \d{2}:\d{2}:\d{2}\. Today's date is \d{4}-\d{2}-\d{2}\.?$"
)

_VOLATILE_CHAIN_PREAMBLE = (
    "Updated volatile context for this turn only "
    "(replaces any earlier home/time/date or pre-search brief context):"
)


def flatten_generated_value(value: Any) -> str:
    """Collapse whitespace so generated context values stay single-line.

    Multiline person/weather attribute values would otherwise leave trailing
    lines outside the marked block and reset the memory fingerprint (#85).
    User Jinja prompts that render ``now()`` or live sensor states are still
    part of the fingerprint and can reset the chain — see README.
    """
    return " ".join(str(value).split())


def wrap_volatile_context(body: str) -> str:
    """Wrap integration-generated home/time context in controlled markers."""
    return f"{VOLATILE_CONTEXT_START}\n{body.strip()}\n{VOLATILE_CONTEXT_END}"


def wrap_presearch_brief(body: str) -> str:
    """Wrap a per-turn live-search brief so it is excluded from the fingerprint."""
    return f"{PRESEARCH_BRIEF_START}\n{body.strip()}\n{PRESEARCH_BRIEF_END}"


def _extract_marked_blocks(
    text: str, start: str, end: str
) -> tuple[str, list[str]]:
    """Remove exact ``start``…``end`` blocks; return (remainder, bodies).

    Unclosed markers are left untouched so user text containing only the
    start token is not silently truncated.
    """
    bodies: list[str] = []
    parts: list[str] = []
    cursor = 0
    while True:
        begin = text.find(start, cursor)
        if begin < 0:
            parts.append(text[cursor:])
            break
        close = text.find(end, begin + len(start))
        if close < 0:
            parts.append(text[cursor:])
            break
        parts.append(text[cursor:begin])
        bodies.append(text[begin + len(start) : close].strip("\n"))
        cursor = close + len(end)
    return "".join(parts), bodies


def _strip_ha_date_time_lines(text: str) -> tuple[str, list[str]]:
    """Remove HA ``DATE_TIME_PROMPT`` rendered lines by exact template match."""
    kept: list[str] = []
    found: list[str] = []
    for line in text.splitlines(keepends=True):
        core = line.rstrip("\r\n")
        # Require the whole line (aside from trailing newline) to be the
        # rendered template — indented / prefixed user lines are preserved.
        if _HA_DATE_TIME_LINE_RE.match(core):
            found.append(core)
            continue
        kept.append(line)
    return "".join(kept), found


def partition_instructions_for_memory(
    instructions: str | None,
) -> tuple[str, str | None]:
    """Split instructions into stable fingerprint text + chained-turn payload.

    Returns ``(stable_instructions, volatile_input_content)``. Marked home
    context, marked pre-search briefs, and HA's generated date/time line are
    removed from the stable text. ``volatile_input_content`` is the system
    input-item body for a ``previous_response_id`` follow-up (xAI rejects
    ``instructions`` together with ``previous_response_id``).
    """
    if not instructions:
        return "", None

    text = instructions
    volatile_parts: list[str] = []

    text, home_bodies = _extract_marked_blocks(
        text, VOLATILE_CONTEXT_START, VOLATILE_CONTEXT_END
    )
    volatile_parts.extend(home_bodies)

    text, brief_bodies = _extract_marked_blocks(
        text, PRESEARCH_BRIEF_START, PRESEARCH_BRIEF_END
    )
    volatile_parts.extend(brief_bodies)

    text, ha_times = _strip_ha_date_time_lines(text)
    volatile_parts.extend(ha_times)

    # Preserve original text outside generated segments — do not normalize
    # whitespace across the whole prompt (that would hide user edits).
    stable = text

    # Only emit a chained payload when we actually removed generated content
    # (including an empty marked block). A dangling start marker alone is
    # left in stable text and must not invent an empty update.
    if not home_bodies and not brief_bodies and not ha_times:
        return stable, None

    body = "\n".join(part.strip() for part in volatile_parts if part is not None)
    if not body.strip():
        # Explicit empty update so prior presence/weather/time is replaced.
        body = (
            "(no person presence, weather, or date/time context this turn)"
        )
    payload = f"{_VOLATILE_CHAIN_PREAMBLE}\n{body}"
    return stable, payload


def strip_volatile_home_context(instructions: str | None) -> str:
    """Return stable instructions with generated volatile segments removed.

    Prefer :func:`partition_instructions_for_memory` when the volatile payload
    is also needed for a chained turn.
    """
    stable, _ = partition_instructions_for_memory(instructions)
    return stable


def volatile_context_input_item(payload: str) -> dict[str, str]:
    """Build a Responses ``input`` system message for chained volatile context."""
    return {"role": "system", "content": payload}


def responses_memory_fingerprint(
    instructions: str | None,
    tools: list[dict[str, Any]] | None,
    *,
    model: str | None = None,
    home_context_enabled: bool | None = None,
) -> str:
    """Hash model + stable instructions + tools (+ home_context setting).

    Generated volatile segments (marked home context, marked pre-search
    briefs, HA date/time line) are excluded so minute-to-minute or presence
    changes do not clear the chain. Toggling home context itself is part of
    the fingerprint when ``home_context_enabled`` is provided.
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
    stable, _ = partition_instructions_for_memory(instructions)
    payload: dict[str, Any] = {
        "model": (model or "").strip(),
        "instructions": stable,
        "tools": tool_sig,
    }
    if home_context_enabled is not None:
        payload["home_context"] = bool(home_context_enabled)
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
