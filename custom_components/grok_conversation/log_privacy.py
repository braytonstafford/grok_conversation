"""Helpers that keep sensitive payloads out of WARNING+ logs.

At INFO and above, log only exception class, HTTP status, and request id.
Full exception text (which may include model output, tool content, prompts,
or voice/transcript payloads) belongs on DEBUG only — and only with
``exc_info`` when the traceback itself is useful.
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
    request_id = getattr(err, "request_id", None)
    if request_id:
        parts.append(f"request_id={request_id}")
    return " ".join(parts)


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
