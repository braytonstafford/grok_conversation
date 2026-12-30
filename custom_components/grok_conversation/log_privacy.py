"""Helpers that keep sensitive payloads out of WARNING+ logs.

At INFO and above, log only exception class, HTTP status / WS close code, and
request id. Full exception text (which may include model output, tool content,
prompts, or voice/transcript payloads) belongs on DEBUG only — and only with
``exc_info`` when the traceback itself is useful.

Home Assistant core often logs ``str(exception)`` at ERROR when an integration
raises (TTS manager, script runner). Raised ``HomeAssistantError`` messages
that can reach those paths must therefore also be metadata-only.
"""

from __future__ import annotations

import logging


def exception_log_meta(err: BaseException) -> str:
    """Compact safe summary for WARNING+ logs (type / status / request_id)."""
    parts: list[str] = [type(err).__name__]
    status = getattr(err, "status_code", None)
    if status is None:
        status = getattr(err, "status", None)
    if status is not None:
        parts.append(f"status={status}")
    close_code = getattr(err, "close_code", None)
    if close_code is None:
        close_code = getattr(err, "ws_close_code", None)
    if close_code is not None:
        parts.append(f"close_code={close_code}")
    request_id = getattr(err, "request_id", None)
    if request_id:
        parts.append(f"request_id={request_id}")
    return " ".join(parts)


def format_ha_error(prefix: str, err: BaseException) -> str:
    """Metadata-only message for ``HomeAssistantError`` HA may log at ERROR."""
    return f"{prefix}: {exception_log_meta(err)}"


def log_exception_at(
    logger: logging.Logger,
    level: int,
    message: str,
    err: BaseException,
    *,
    exc_info: bool = False,
) -> None:
    """Log ``message`` with safe meta at ``level``; full detail at DEBUG.

    ``exc_info`` applies only to the DEBUG record so traceback text that
    embeds ``str(err)`` cannot leak payloads at WARNING+.
    """
    logger.log(level, "%s: %s", message, exception_log_meta(err))
    logger.debug("%s detail: %s", message, err, exc_info=exc_info)
