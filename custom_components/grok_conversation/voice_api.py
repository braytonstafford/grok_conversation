"""Async helpers for xAI TTS and STT HTTP / WebSocket APIs."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import logging
import re
import struct
from collections.abc import AsyncIterator
from typing import Any
from urllib.parse import urlencode

from aiohttp import (
    ClientError,
    ClientSession,
    ClientTimeout,
    ClientWSTimeout,
    FormData,
    WSMsgType,
)

from .voice_const import (
    XAI_STT_URL,
    XAI_TTS_MAX_CHARS,
    XAI_TTS_URL,
    XAI_TTS_WS_DELTA_MAX_CHARS,
    XAI_TTS_WS_URL,
    XAI_VOICES,
    XAI_VOICES_URL,
    normalize_stt_language,
    normalize_tts_language,
)

_LOGGER = logging.getLogger(__name__)

_TIMEOUT_SHORT = ClientTimeout(total=20)
_TIMEOUT_TTS = ClientTimeout(total=60)
# ws_connect expects ClientWSTimeout (receive / close), not ClientTimeout.
_TIMEOUT_TTS_WS = ClientWSTimeout(ws_receive=30.0, ws_close=10.0)
_TTS_WS_CONNECT_TIMEOUT = 30.0
_TIMEOUT_STT = ClientTimeout(total=120)


class XAIVoiceError(Exception):
    """Raised when an xAI voice API call fails."""

    def __init__(self, message: str, *, status: int | None = None) -> None:
        super().__init__(message)
        self.status = status


def _pcm16_to_wav(pcm: bytes, sample_rate: int, channels: int = 1) -> bytes:
    """Wrap raw s16le PCM in a minimal WAV header."""
    bits_per_sample = 16
    byte_rate = sample_rate * channels * bits_per_sample // 8
    block_align = channels * bits_per_sample // 8
    data_size = len(pcm)
    header = struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF",
        36 + data_size,
        b"WAVE",
        b"fmt ",
        16,  # PCM fmt chunk size
        1,  # audio format PCM
        channels,
        sample_rate,
        byte_rate,
        block_align,
        bits_per_sample,
        b"data",
        data_size,
    )
    return header + pcm


async def async_validate_voice_access(
    session: ClientSession, api_key: str
) -> tuple[bool, str]:
    """
    Check whether the API key can use xAI voice endpoints.

    Returns (ok, detail_message).
    """
    headers = {"Authorization": f"Bearer {api_key}"}
    # Prefer lightweight voices list if available
    try:
        async with session.get(
            XAI_VOICES_URL, headers=headers, timeout=_TIMEOUT_SHORT
        ) as resp:
            if resp.status == 200:
                return True, "Voice API accessible (voices list OK)"
            if resp.status in (401, 403):
                text = await resp.text()
                return False, f"API key rejected for voice ({resp.status}): {text[:200]}"
            # 404 = endpoint path differs; fall through to TTS probe
            _LOGGER.debug("Voices list returned %s, probing TTS", resp.status)
    except (ClientError, TimeoutError) as err:
        _LOGGER.debug("Voices list failed: %s", err)

    # Tiny TTS probe
    try:
        async with session.post(
            XAI_TTS_URL,
            headers={**headers, "Content-Type": "application/json"},
            json={
                "text": "Hi",
                "voice_id": "eve",
                "language": "en",
                "output_format": {
                    "codec": "mp3",
                    "sample_rate": 24000,
                    "bit_rate": 64000,
                },
            },
            timeout=_TIMEOUT_TTS,
        ) as resp:
            if resp.status == 200:
                return True, "Voice API accessible (TTS probe OK)"
            text = await resp.text()
            if resp.status in (401, 403):
                return (
                    False,
                    "This API key cannot access xAI Voice (TTS/STT). "
                    "Enable Voice in the xAI console or create a key with voice permissions. "
                    f"({resp.status})",
                )
            return False, f"Voice probe failed ({resp.status}): {text[:240]}"
    except (ClientError, TimeoutError) as err:
        return False, f"Could not reach xAI Voice API: {err}"


async def async_list_voices(
    session: ClientSession, api_key: str
) -> dict[str, str]:
    """Return voice_id → name mapping (falls back to built-in catalog)."""
    headers = {"Authorization": f"Bearer {api_key}"}
    try:
        async with session.get(
            XAI_VOICES_URL, headers=headers, timeout=_TIMEOUT_SHORT
        ) as resp:
            if resp.status != 200:
                return dict(XAI_VOICES)
            data = await resp.json(content_type=None)
    except (ClientError, TimeoutError, ValueError):
        return dict(XAI_VOICES)

    voices: dict[str, str] = {}
    items = data if isinstance(data, list) else data.get("voices") or data.get("data") or []
    for item in items:
        if not isinstance(item, dict):
            continue
        vid = item.get("voice_id") or item.get("id") or item.get("name")
        name = item.get("name") or item.get("display_name") or vid
        if vid:
            voices[str(vid)] = str(name)
    return voices or dict(XAI_VOICES)


def _clamp_tts_speed(speed: float) -> float:
    """Clamp speech speed to the documented 0.7–1.5 range."""
    return max(0.7, min(1.5, float(speed)))


async def async_tts(
    session: ClientSession,
    api_key: str,
    *,
    text: str,
    voice_id: str = "eve",
    language: str = "en",
    speed: float = 1.0,
) -> bytes:
    """Synthesize speech via unary POST /v1/tts; returns raw MP3 bytes."""
    if not text or not text.strip():
        raise XAIVoiceError("Empty TTS text")
    message = text.strip()
    if len(message) > XAI_TTS_MAX_CHARS:
        message = message[:XAI_TTS_MAX_CHARS]

    lang = normalize_tts_language(language)
    payload: dict[str, Any] = {
        "text": message,
        "voice_id": voice_id or "eve",
        "language": lang,
        "output_format": {
            "codec": "mp3",
            "sample_rate": 24000,
            "bit_rate": 128000,
        },
    }
    if speed and abs(speed - 1.0) > 0.01:
        payload["speed"] = _clamp_tts_speed(speed)

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    try:
        async with session.post(
            XAI_TTS_URL, headers=headers, json=payload, timeout=_TIMEOUT_TTS
        ) as resp:
            body = await resp.read()
            if resp.status != 200:
                detail = body.decode("utf-8", errors="replace")[:300]
                raise XAIVoiceError(
                    f"xAI TTS failed ({resp.status}): {detail}",
                    status=resp.status,
                )
            content_type = (resp.headers.get("Content-Type") or "").lower()
            if "application/json" in content_type:
                data = json.loads(body)
                audio_b64 = data.get("audio")
                if not audio_b64:
                    raise XAIVoiceError("TTS JSON response missing audio")
                return base64.b64decode(audio_b64)
            return body
    except (ClientError, TimeoutError) as err:
        raise XAIVoiceError(f"xAI TTS network error: {err}") from err


async def async_tts_stream(
    session: ClientSession,
    api_key: str,
    *,
    text_parts: AsyncIterator[str],
    voice_id: str = "eve",
    language: str = "en",
    speed: float = 1.0,
    optimize_streaming_latency: int = 1,
) -> AsyncIterator[bytes]:
    """Stream MP3 audio via the documented WebSocket TTS endpoint.

    Protocol (docs.grok.com Text to Speech → Streaming TTS):
    connect ``wss://…/v1/tts?...``, send ``text.delta`` / ``text.done``,
    receive ``audio.delta`` (base64) then ``audio.done``.

    Text is sent on a background task so ``audio.delta`` frames can be
    yielded as soon as the server produces them (including before
    ``text.done``), avoiding a send/receive stall under flow control.
    """
    lang = normalize_tts_language(language)
    query: dict[str, str] = {
        "language": lang,
        "voice": voice_id or "eve",
        "codec": "mp3",
        "sample_rate": "24000",
        "bit_rate": "128000",
        "optimize_streaming_latency": str(
            max(0, min(2, int(optimize_streaming_latency)))
        ),
    }
    if speed and abs(float(speed) - 1.0) > 0.01:
        query["speed"] = str(_clamp_tts_speed(speed))

    url = f"{XAI_TTS_WS_URL}?{urlencode(query)}"
    headers = {"Authorization": f"Bearer {api_key}"}
    ws_cm = session.ws_connect(
        url,
        headers=headers,
        heartbeat=30,
        timeout=_TIMEOUT_TTS_WS,
    )

    try:
        try:
            ws = await asyncio.wait_for(
                ws_cm.__aenter__(), timeout=_TTS_WS_CONNECT_TIMEOUT
            )
        except TimeoutError as err:
            with contextlib.suppress(Exception):
                await ws_cm.__aexit__(type(err), err, err.__traceback__)
            raise XAIVoiceError(
                f"xAI TTS WebSocket connect timed out after "
                f"{_TTS_WS_CONNECT_TIMEOUT:.0f}s"
            ) from err

        send_error: BaseException | None = None
        send_task: asyncio.Task[None] | None = None
        got_audio = False
        try:

            async def _send_text() -> None:
                nonlocal send_error
                sent_any = False
                try:
                    async for part in text_parts:
                        if not part:
                            continue
                        # Split oversized deltas (documented per-message cap).
                        offset = 0
                        while offset < len(part):
                            delta = part[
                                offset : offset + XAI_TTS_WS_DELTA_MAX_CHARS
                            ]
                            offset += XAI_TTS_WS_DELTA_MAX_CHARS
                            await ws.send_json(
                                {"type": "text.delta", "delta": delta}
                            )
                            sent_any = True
                    if not sent_any:
                        raise XAIVoiceError("Empty TTS text")
                    await ws.send_json({"type": "text.done"})
                except BaseException as err:
                    send_error = err
                    with contextlib.suppress(Exception):
                        await ws.close()
                    raise

            send_task = asyncio.create_task(_send_text())
            try:
                async for msg in ws:
                    if msg.type == WSMsgType.TEXT:
                        try:
                            event = json.loads(msg.data)
                        except (TypeError, ValueError) as err:
                            raise XAIVoiceError(
                                f"xAI TTS stream returned invalid JSON: {err}"
                            ) from err
                        if not isinstance(event, dict):
                            raise XAIVoiceError(
                                "xAI TTS stream event was not an object"
                            )
                        event_type = event.get("type")
                        if event_type == "audio.delta":
                            delta = event.get("delta")
                            if not isinstance(delta, str) or not delta:
                                continue
                            try:
                                chunk = base64.b64decode(delta)
                            except (TypeError, ValueError) as err:
                                raise XAIVoiceError(
                                    "xAI TTS stream audio decode failed: "
                                    f"{err}"
                                ) from err
                            if chunk:
                                got_audio = True
                                yield chunk
                        elif event_type == "audio.done":
                            if not got_audio:
                                raise XAIVoiceError(
                                    "xAI TTS stream completed with no audio"
                                )
                            return
                        elif event_type == "error":
                            raise XAIVoiceError(
                                f"xAI TTS stream error: "
                                f"{event.get('message') or event}"
                            )
                        # Ignore session.updated / audio.clear / unknown.
                    elif msg.type in (
                        WSMsgType.CLOSED,
                        WSMsgType.CLOSE,
                        WSMsgType.CLOSING,
                    ):
                        raise XAIVoiceError(
                            "xAI TTS WebSocket closed before audio.done"
                        )
                    elif msg.type == WSMsgType.ERROR:
                        raise XAIVoiceError(
                            f"xAI TTS WebSocket error: {ws.exception()}"
                        )
                raise XAIVoiceError(
                    "xAI TTS stream ended before audio.done"
                )
            finally:
                if send_task is not None and not send_task.done():
                    send_task.cancel()
                    with contextlib.suppress(asyncio.CancelledError):
                        await send_task
                elif send_task is not None:
                    with contextlib.suppress(Exception):
                        await send_task
                if send_error is not None and not got_audio:
                    # Prefer sender failure (e.g. empty text) for fallback.
                    if isinstance(send_error, XAIVoiceError):
                        raise send_error
                    if isinstance(send_error, Exception):
                        raise XAIVoiceError(
                            f"xAI TTS WebSocket send failed: {send_error}"
                        ) from send_error
                    raise send_error
        finally:
            await ws_cm.__aexit__(None, None, None)
    except XAIVoiceError:
        raise
    except ClientError as err:
        raise XAIVoiceError(f"xAI TTS WebSocket network error: {err}") from err
    except Exception as err:
        # Catch protocol / unexpected failures so the entity can fall back.
        raise XAIVoiceError(f"xAI TTS WebSocket failed: {err}") from err


def _normalize_stt_keyterms(keyterms: str | list[str] | None) -> list[str]:
    """Parse keyterm option into xAI-safe list (max 100 × 50 chars)."""
    from .voice_const import STT_KEYTERM_MAX, STT_KEYTERM_MAX_CHARS

    if keyterms is None:
        return []
    if isinstance(keyterms, list):
        raw = [str(item).strip() for item in keyterms]
    else:
        text = str(keyterms).strip()
        if not text:
            return []
        raw = [part.strip() for part in re.split(r"[\n,;]+", text) if part.strip()]
    out: list[str] = []
    seen: set[str] = set()
    for term in raw:
        clipped = term[:STT_KEYTERM_MAX_CHARS]
        if not clipped or clipped in seen:
            continue
        seen.add(clipped)
        out.append(clipped)
        if len(out) >= STT_KEYTERM_MAX:
            break
    return out


async def async_stt(
    session: ClientSession,
    api_key: str,
    *,
    audio: bytes,
    language: str | None = "en",
    sample_rate: int = 16000,
    is_raw_pcm: bool = False,
    channels: int = 1,
    filename: str = "audio.wav",
    content_type: str = "audio/wav",
    keyterms: str | list[str] | None = None,
    filler_words: bool | None = None,
    vad_threshold: float | None = None,
) -> str:
    """Transcribe audio bytes; returns transcript text.

    Optional ``keyterms``, ``filler_words``, and ``vad_threshold`` map to xAI
    STT form fields. Defaults match the API (no keyterms, strip fillers, VAD
    off) so omitted options leave request shape unchanged.
    """
    if not audio:
        raise XAIVoiceError("Empty audio for STT")

    if is_raw_pcm:
        # Prefer WAV wrapper for reliability
        audio = _pcm16_to_wav(audio, sample_rate=sample_rate, channels=channels)
        filename = "audio.wav"
        content_type = "audio/wav"

    lang = normalize_stt_language(language)
    headers = {"Authorization": f"Bearer {api_key}"}

    form = FormData()
    # Fields before file (xAI ignores options sent after the file part)
    if lang:
        form.add_field("language", lang)
        form.add_field("format", "true")
    for term in _normalize_stt_keyterms(keyterms):
        form.add_field("keyterm", term)
    if filler_words is True:
        form.add_field("filler_words", "true")
    if vad_threshold is not None:
        try:
            threshold = float(vad_threshold)
        except (TypeError, ValueError):
            threshold = 0.0
        # Non-numeric / out of [0, 1] → omit (xAI default = disabled)
        if 0 < threshold <= 1:
            form.add_field("vad_threshold", str(threshold))
    form.add_field(
        "file",
        audio,
        filename=filename,
        content_type=content_type,
    )

    try:
        async with session.post(
            XAI_STT_URL, headers=headers, data=form, timeout=_TIMEOUT_STT
        ) as resp:
            if resp.status != 200:
                detail = (await resp.text())[:300]
                raise XAIVoiceError(
                    f"xAI STT failed ({resp.status}): {detail}",
                    status=resp.status,
                )
            data = await resp.json(content_type=None)
    except (ClientError, TimeoutError) as err:
        raise XAIVoiceError(f"xAI STT network error: {err}") from err

    text = data.get("text") if isinstance(data, dict) else None
    if text is None:
        raise XAIVoiceError(f"Unexpected STT response: {str(data)[:200]}")
    return str(text).strip()
