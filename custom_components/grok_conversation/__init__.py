"""The Grok Conversation integration."""

from __future__ import annotations

import base64
import inspect
from mimetypes import guess_file_type
from pathlib import Path
from types import MappingProxyType
from typing import Any, cast
from urllib.parse import urlparse

import openai
from openai.types.chat import ChatCompletionMessageParam
from openai.types.images_response import ImagesResponse
import voluptuous as vol

from homeassistant.auth.permissions.const import POLICY_READ
from homeassistant.config_entries import ConfigEntry, ConfigSubentry
from homeassistant.const import CONF_API_KEY, Platform
from homeassistant.core import (
    Context,
    HomeAssistant,
    ServiceCall,
    ServiceResponse,
    SupportsResponse,
)
from homeassistant.exceptions import (
    ConfigEntryAuthFailed,
    ConfigEntryNotReady,
    HomeAssistantError,
    ServiceValidationError,
    Unauthorized,
    UnknownUser,
)
from homeassistant.helpers import (
    config_validation as cv,
    device_registry as dr,
    entity_registry as er,
    selector,
)
from homeassistant.helpers.aiohttp_client import async_get_clientsession
from homeassistant.helpers.httpx_client import get_async_client
from homeassistant.helpers.typing import ConfigType

from .api_helpers import (
    async_chat_completion,
    async_responses_completion,
    extract_usage,
    is_xai_auth_error,
    search_filters_from_options,
)
from .log_privacy import format_ha_error
from .config_flow import (
    RECOMMENDED_CONVERSATION_OPTIONS,
    api_key_unique_id,
    extract_conversation_options,
    extract_parent_options,
)
from .const import (
    CONF_CHAT_MODEL,
    CONF_FALLBACK_MODEL,
    CONF_FAST_MODEL,
    CONF_FILENAMES,
    CONF_IMAGE_MODEL,
    CONF_LIVE_SEARCH,
    CONF_LOCATION_CONTEXT,
    CONF_MAX_TOKENS,
    CONF_PROMPT,
    CONF_REASONING_EFFORT,
    CONF_SHOW_CITATIONS,
    CONF_TEMPERATURE,
    CONF_TOP_P,
    CONF_VISION_MODEL,
    DEFAULT_AI_TASK_NAME,
    DEFAULT_CONVERSATION_NAME,
    DOMAIN,
    IMAGE_ASPECT_RATIOS,
    IMAGE_EDIT_MAX_BYTES,
    IMAGE_EDIT_MAX_IMAGES,
    IMAGE_EDIT_MAX_TOTAL_BYTES,
    IMAGE_EDIT_MIME_TYPES,
    IMAGE_EDIT_MODEL_PREFIXES,
    IMAGE_QUALITIES,
    IMAGE_QUALITY_DOCUMENTED,
    IMAGE_RESOLUTIONS,
    IMAGE_RESPONSE_FORMATS,
    IMAGE_SIZES,
    IMAGE_STYLES,
    LIVE_SEARCH_OFF,
    LOGGER,
    RECOMMENDED_AI_TASK_OPTIONS,
    RECOMMENDED_CHAT_MODEL,
    RECOMMENDED_FALLBACK_MODEL,
    RECOMMENDED_FAST_MODEL,
    RECOMMENDED_IMAGE_GENERATION_MODEL,
    RECOMMENDED_MAX_TOKENS,
    RECOMMENDED_TEMPERATURE,
    RECOMMENDED_TOP_P,
    RECOMMENDED_VISION_MODEL,
    RETIRED_CHAT_MODELS,
    RETIRED_VISION_MODELS,
    SERVICE_ASK,
    SERVICE_CLEAR_MEMORY,
    SERVICE_GENERATE_CONTENT,
    SERVICE_GENERATE_IMAGE,
    SERVICE_HOME_BRIEFING,
    SERVICE_PHOTO_ANALYSIS,
    SERVICE_QUERY_IMAGE,
    SERVICE_RESET_STATS,
    SIZE_TO_ASPECT_RATIO,
    remap_retired_chat_model,
)
from .entity import resolve_vision_model
from .usage import UsageTracker
from .voice_api import async_validate_voice_access

PLATFORMS = (
    Platform.AI_TASK,
    Platform.CONVERSATION,
    Platform.SENSOR,
    Platform.TTS,
    Platform.STT,
)
CONFIG_SCHEMA = cv.config_entry_only_config_schema(DOMAIN)

OpenAIConfigEntry = ConfigEntry  # runtime_data: openai.AsyncClient

# One deprecation WARNING per field per Home Assistant run.
_DEPRECATED_FIELD_WARNED: set[str] = set()
_RETIRED_VISION_WARNED = False
_QUALITY_UNSUPPORTED_WARNED = False


def _warn_deprecated_image_field(field: str, message: str) -> None:
    """Log a one-shot deprecation warning for a generate_image field."""
    if field in _DEPRECATED_FIELD_WARNED:
        return
    _DEPRECATED_FIELD_WARNED.add(field)
    LOGGER.warning(message)


def model_supports_image_quality(model: str | None) -> bool:
    """Return True if ``quality`` is documented for this imagine model.

    xAI only supports ``quality`` on ``grok-imagine-image-2.0`` (and dated /
    ``-latest`` aliases that start with ``grok-imagine-image-2.0-``).
    """
    mid = (model or "").strip().lower()
    if not mid:
        return False
    return mid == "grok-imagine-image-2.0" or mid.startswith(
        "grok-imagine-image-2.0-"
    )


def model_supports_image_edit(model: str | None) -> bool:
    """Return True if xAI docs show this model on ``/v1/images/edits``.

    Documented edit examples use ``grok-imagine-image-2.0`` (recommended)
    and the retired ``grok-imagine-image-quality`` slug (plus dated /
    ``-latest`` aliases). After Nov 2 2026, quality redirects to 2.0 at
    quality low. Base ``grok-imagine-image`` is generation-only.
    """
    mid = (model or "").strip().lower()
    if not mid:
        return False
    for prefix in IMAGE_EDIT_MODEL_PREFIXES:
        if mid == prefix or mid.startswith(f"{prefix}-"):
            return True
    return False


def require_edit_capable_model(model: str) -> None:
    """Raise if ``model`` is not documented for ``/v1/images/edits``."""
    if not model_supports_image_edit(model):
        raise HomeAssistantError(
            f"Model '{model}' does not support image editing with a reference "
            "image. The default grok-imagine-image is generation-only; use "
            "grok-imagine-image-2.0."
        )


def normalize_image_edit_mime(mime_type: str | None) -> str:
    """Normalize a MIME type for image-edit validation."""
    mime = (mime_type or "").partition(";")[0].strip().lower()
    if mime == "image/jpg":
        return "image/jpeg"
    return mime


def sniff_image_mime(data: bytes) -> str | None:
    """Detect JPEG/PNG/WebP from magic bytes; return MIME or None."""
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    return None


def validate_reference_image_bytes(
    data: bytes, mime_type: str | None = None
) -> str:
    """Validate reference image bytes; return sniffed MIME.

    Never logs image bytes. Magic-byte sniff wins over a declared type.
    Per-image ceiling is ``IMAGE_EDIT_MAX_BYTES`` (10 MB).
    """
    size = len(data)
    if size == 0:  # empty in-memory payload
        raise HomeAssistantError("Reference image is empty")
    if size > IMAGE_EDIT_MAX_BYTES:
        raise HomeAssistantError(
            f"Reference image is {size} bytes; limit is "
            f"{IMAGE_EDIT_MAX_BYTES} bytes (10 MB)"
        )
    sniffed = sniff_image_mime(data)
    if sniffed is None:
        declared = normalize_image_edit_mime(mime_type)
        raise HomeAssistantError(
            "Reference image content is unrecognized "
            f"(declared {declared or 'unknown'}); must be JPEG, PNG, or WebP"
        )
    return sniffed


def _stat_file_size(path: Path) -> int:
    """Return on-disk size; raise if the path is missing."""
    if not path.exists():
        raise HomeAssistantError(f"`{path}` does not exist")
    return path.stat().st_size


def _read_path_bytes(path: Path) -> bytes:
    """Read file bytes off the event loop (no logging of contents)."""
    return path.read_bytes()


def _stat_and_read_path(
    path: Path, max_bytes: int = IMAGE_EDIT_MAX_BYTES
) -> bytes:
    """Stat then read; reject oversize before loading bytes into memory."""
    size = _stat_file_size(path)
    if size == 0:  # empty on-disk file
        raise HomeAssistantError("Reference image file is empty")
    if size > max_bytes:
        raise HomeAssistantError(
            f"Reference image is {size} bytes; limit is "
            f"{max_bytes} bytes (10 MB)"
        )
    return _read_path_bytes(path)


def reference_image_data_uri(
    data: bytes, mime_type: str | None = None
) -> dict[str, str]:
    """Build an xAI edit ``image`` / ``images[]`` object from raw bytes."""
    mime = validate_reference_image_bytes(data, mime_type)
    encoded = base64.b64encode(data).decode("ascii")
    return {
        "url": f"data:{mime};base64,{encoded}",
        "type": "image_url",
    }


def build_image_edit_body(
    call_data: dict[str, Any],
    model: str,
    reference_images: list[dict[str, str]],
) -> dict[str, Any]:
    """Build JSON body for ``POST /v1/images/edits`` (not multipart).

    xAI rejects the OpenAI SDK ``images.edit()`` multipart path; callers must
    POST application/json with ``image`` or ``images``.
    """
    if not reference_images:
        raise HomeAssistantError("Reference image is required for image editing")
    if len(reference_images) > IMAGE_EDIT_MAX_IMAGES:
        raise HomeAssistantError(
            f"At most {IMAGE_EDIT_MAX_IMAGES} reference images are supported"
        )
    if not model_supports_image_edit(model):
        raise HomeAssistantError(
            f"Model '{model}' does not support image editing with a reference "
            "image. Use grok-imagine-image-2.0."
        )

    # Reuse generate kwargs for n / response_format / aspect_ratio / etc.
    gen_kwargs = build_image_generate_kwargs(call_data, model)
    body: dict[str, Any] = {
        "model": model,
        "prompt": call_data[CONF_PROMPT],
        "n": gen_kwargs["n"],
        "response_format": gen_kwargs["response_format"],
    }
    if len(reference_images) == 1:
        body["image"] = reference_images[0]
    else:
        body["images"] = reference_images
    extra = gen_kwargs.get("extra_body") or {}
    body.update(extra)
    return body


async def async_images_edit(
    client: openai.AsyncClient,
    body: dict[str, Any],
) -> ImagesResponse:
    """POST ``/images/edits`` as JSON (xAI does not accept multipart edits)."""
    return await client.post(
        "/images/edits",
        body=body,
        cast_to=ImagesResponse,
    )


async def async_generate_or_edit_image(
    client: openai.AsyncClient,
    *,
    model: str,
    call_data: dict[str, Any],
    reference_images: list[dict[str, str]] | None = None,
) -> ImagesResponse:
    """Generate (no refs) or edit (with refs) via the documented xAI endpoints."""
    if reference_images:
        body = build_image_edit_body(call_data, model, reference_images)
        return await async_images_edit(client, body)
    kwargs = build_image_generate_kwargs(call_data, model)
    return await client.images.generate(**kwargs)


async def _async_check_entity_read_permission(
    hass: HomeAssistant,
    context: Context | None,
    entity_id: str,
) -> None:
    """Ensure entity exists and the caller may ``POLICY_READ`` it."""
    if hass.states.get(entity_id) is None:
        raise HomeAssistantError(f"Entity `{entity_id}` not found")
    if context is None or context.user_id is None:
        return
    user = await hass.auth.async_get_user(context.user_id)
    if user is None:
        raise UnknownUser(context=context)
    if not user.permissions.check_entity(entity_id, POLICY_READ):
        raise Unauthorized(
            context=context,
            entity_id=entity_id,
            permission=POLICY_READ,
        )


def _track_total_bytes(total: int, added: int) -> int:
    """Accumulate reference bytes; raise if aggregate exceeds 20 MB."""
    new_total = total + added
    if new_total > IMAGE_EDIT_MAX_TOTAL_BYTES:
        raise HomeAssistantError(
            f"Reference images total {new_total} bytes; limit is "
            f"{IMAGE_EDIT_MAX_TOTAL_BYTES} bytes (20 MB)"
        )
    return new_total


def _resolve_local_reference_path(ref: str) -> Path:
    """Resolve a local reference path for allowlist check and subsequent read."""
    return Path(ref).expanduser().resolve()


async def async_reference_images_from_attachments(
    hass: HomeAssistant,
    attachments: list[Any],
) -> list[dict[str, str]]:
    """Convert HA ``conversation.Attachment`` objects to xAI edit image objects."""
    if len(attachments) > IMAGE_EDIT_MAX_IMAGES:
        raise HomeAssistantError(
            f"At most {IMAGE_EDIT_MAX_IMAGES} reference images are supported"
        )
    paths: list[tuple[Path, str | None]] = []
    for attachment in attachments:
        mime = getattr(attachment, "mime_type", None)
        path = getattr(attachment, "path", None)
        if path is None:
            raise HomeAssistantError("Attachment path is missing")
        paths.append((Path(path), mime))

    def _read() -> list[dict[str, str]]:
        images: list[dict[str, str]] = []
        total = 0
        for path, mime in paths:
            data = _stat_and_read_path(path)
            total = _track_total_bytes(total, len(data))
            guessed, _ = guess_file_type(str(path))
            images.append(reference_image_data_uri(data, mime or guessed))
        return images

    return await hass.async_add_executor_job(_read)


async def async_resolve_reference_images(
    hass: HomeAssistant,
    references: list[str],
    *,
    context: Context | None = None,
) -> list[dict[str, str]]:
    """Resolve service ``reference_images`` to xAI edit image objects.

    Each entry may be an ``http(s)`` URL, ``media-source://`` id, ``camera.`` /
    ``image.`` entity id, or a local path under ``allowlist_external_dirs``.
    """
    refs = [r.strip() for r in references if r and str(r).strip()]
    if len(refs) > IMAGE_EDIT_MAX_IMAGES:
        raise HomeAssistantError(
            f"At most {IMAGE_EDIT_MAX_IMAGES} reference images are supported"
        )
    if not refs:
        return []

    resolved: list[dict[str, str]] = []
    total = 0
    for ref in refs:
        if ref.startswith(("http://", "https://")):
            # Public URL — documented by xAI; no local size/mime check.
            resolved.append({"url": ref, "type": "image_url"})
            continue

        if ref.startswith("media-source://"):
            from homeassistant.components import media_source

            media = await media_source.async_resolve_media(hass, ref, None)
            if media.path is None:
                raise HomeAssistantError(
                    "Only local media-source attachments are supported "
                    "for image edits"
                )
            path = Path(media.path)
            data = await hass.async_add_executor_job(_stat_and_read_path, path)
            total = _track_total_bytes(total, len(data))
            guessed, _ = guess_file_type(str(path))
            resolved.append(
                reference_image_data_uri(
                    data, media.mime_type or guessed
                )
            )
            continue

        domain = ref.split(".", 1)[0] if "." in ref else ""
        if domain in ("camera", "image") and "://" not in ref and not ref.startswith(
            "/"
        ):
            from homeassistant.components import camera, image as image_comp

            await _async_check_entity_read_permission(hass, context, ref)
            integration = camera if domain == "camera" else image_comp
            image_data = await integration.async_get_image(hass, ref)
            total = _track_total_bytes(total, len(image_data.content))
            resolved.append(
                reference_image_data_uri(
                    image_data.content, image_data.content_type
                )
            )
            continue

        # Resolve once in the executor, allowlist-check that path, then read
        # the same resolved path (avoids symlink TOCTOU between check and read).
        path = await hass.async_add_executor_job(
            _resolve_local_reference_path, ref
        )
        allowed = await hass.async_add_executor_job(
            hass.config.is_allowed_path, str(path)
        )
        if not allowed:
            raise HomeAssistantError(
                f"Path `{ref}` is not allowed "
                "(add it to allowlist_external_dirs)"
            )
        data = await hass.async_add_executor_job(_stat_and_read_path, path)
        total = _track_total_bytes(total, len(data))
        guessed, _ = guess_file_type(str(path))
        resolved.append(reference_image_data_uri(data, guessed))

    return resolved


def build_image_generate_kwargs(call_data: dict[str, Any], model: str) -> dict[str, Any]:
    """Build kwargs for client.images.generate from service call data.

    Never sends ``size`` or ``style``. Sends documented ``quality``
    (``low``/``medium``/``auto``) via ``extra_body`` only when the model
    supports it (``grok-imagine-image-2.0``).
    """
    global _QUALITY_UNSUPPORTED_WARNED

    aspect_ratio = call_data.get("aspect_ratio")
    size = call_data.get("size")
    style = call_data.get("style")
    quality = call_data.get("quality")
    resolution = call_data.get("resolution")
    n = int(call_data.get("n", 1))
    response_format = call_data.get("response_format", "url")

    if style is not None:
        _warn_deprecated_image_field(
            "style",
            "generate_image field 'style' is deprecated and ignored by xAI; "
            "it will be removed in a future release.",
        )

    if size is not None:
        mapped = SIZE_TO_ASPECT_RATIO.get(size)
        if aspect_ratio is None and mapped:
            aspect_ratio = mapped
            _warn_deprecated_image_field(
                "size",
                "generate_image field 'size' is deprecated; mapped to "
                "aspect_ratio. It will be removed in a future release.",
            )
            LOGGER.debug(
                "generate_image deprecated size mapped: %r → aspect_ratio %r",
                size,
                mapped,
            )
        else:
            _warn_deprecated_image_field(
                "size",
                "generate_image field 'size' is deprecated and ignored "
                "(aspect_ratio already set). It will be removed in a future "
                "release.",
            )
            LOGGER.debug(
                "generate_image deprecated size ignored: %r "
                "(aspect_ratio already %r)",
                size,
                aspect_ratio,
            )

    if quality is not None and quality not in IMAGE_QUALITY_DOCUMENTED:
        _warn_deprecated_image_field(
            "quality",
            "generate_image field 'quality' has a deprecated value and is "
            "ignored (use low|medium|auto for grok-imagine-image-2.0). "
            "It will be removed in a future release.",
        )
        LOGGER.debug(
            "generate_image deprecated quality value ignored: %r", quality
        )
        quality = None

    if quality is not None and not model_supports_image_quality(model):
        if not _QUALITY_UNSUPPORTED_WARNED:
            _QUALITY_UNSUPPORTED_WARNED = True
            LOGGER.warning(
                "generate_image field 'quality' is only supported for "
                "grok-imagine-image-2.0; ignoring for model '%s'.",
                model,
            )
        quality = None

    kwargs: dict[str, Any] = {
        "model": model,
        "prompt": call_data[CONF_PROMPT],
        "n": n,
        "response_format": response_format,
    }
    extra_body: dict[str, Any] = {}
    if aspect_ratio is not None:
        extra_body["aspect_ratio"] = aspect_ratio
    if resolution is not None:
        extra_body["resolution"] = resolution
    if quality is not None:
        extra_body["quality"] = quality
    if extra_body:
        kwargs["extra_body"] = extra_body
    return kwargs


def format_images_response(
    response: ImagesResponse,
    *,
    model: str,
    response_format: str,
) -> dict[str, Any]:
    """Format an ImagesResponse into a backward-compatible service result."""
    if not response.data:
        raise HomeAssistantError("Image generation returned empty data")

    images: list[dict[str, Any]] = []
    for item in response.data:
        entry: dict[str, Any] = {}
        url = getattr(item, "url", None)
        b64 = getattr(item, "b64_json", None)
        mime = getattr(item, "mime_type", None)
        if url:
            entry["url"] = url
        if b64:
            entry["b64_json"] = b64
        if mime:
            entry["mime_type"] = mime
        if "url" not in entry and "b64_json" not in entry:
            raise HomeAssistantError(
                "Image generation response missing url and b64_json"
            )
        images.append(entry)

    result: dict[str, Any] = {"model": model, "images": images}
    if response_format == "url" and images[0].get("url"):
        result["url"] = images[0]["url"]
    revised = getattr(response.data[0], "revised_prompt", None)
    if revised:
        result["revised_prompt"] = revised
    return result


def resolve_service_vision_model(
    call_model: str | None,
    entry_options: MappingProxyType[str, Any] | dict[str, Any],
) -> str:
    """Resolve vision model for image services with retired-id guard.

    Prefer the entry chat model when it supports images (shared #36
    resolution). Fall back to ``vision_model`` / recommended. Per-call
    overrides that use retired ``grok-2-vision-*`` ids are remapped.
    """
    global _RETIRED_VISION_WARNED

    if call_model:
        if call_model in RETIRED_VISION_MODELS:
            if not _RETIRED_VISION_WARNED:
                _RETIRED_VISION_WARNED = True
                LOGGER.warning(
                    "Vision model '%s' is retired; using '%s' instead. "
                    "Update your automation or integration options.",
                    call_model,
                    RECOMMENDED_VISION_MODEL,
                )
            return RECOMMENDED_VISION_MODEL
        return remap_retired_chat_model(call_model, RECOMMENDED_VISION_MODEL)

    chat = remap_retired_chat_model(
        entry_options.get(CONF_CHAT_MODEL),
        RECOMMENDED_CHAT_MODEL,
    )
    return resolve_vision_model(dict(entry_options), chat)


def encode_file(file_path: str) -> tuple[str, str]:
    """Return base64 version of file contents."""
    try:
        mime_type, _ = guess_file_type(file_path)
        if mime_type is None:
            mime_type = "application/octet-stream"
        with open(file_path, "rb") as image_file:
            return (mime_type, base64.b64encode(image_file.read()).decode("utf-8"))
    except (OSError, IOError) as err:
        LOGGER.debug(
            "Error reading file %s detail: %s", file_path, err, exc_info=True
        )
        raise HomeAssistantError(
            format_ha_error(f"Error reading file {Path(file_path).name}", err)
        ) from err


def _validate_config_entry(hass: HomeAssistant, entry_id: str) -> OpenAIConfigEntry:
    """Validate and return config entry."""
    entry = hass.config_entries.async_get_entry(entry_id)
    if entry is None or entry.domain != DOMAIN:
        raise ServiceValidationError(
            translation_domain=DOMAIN,
            translation_key="invalid_config_entry",
            translation_placeholders={"config_entry": entry_id},
        )
    return entry  # type: ignore[return-value]


def conversation_options(
    entry: ConfigEntry,
    *,
    hass: HomeAssistant | None = None,
    conversation_entity_id: str | None = None,
    conversation_subentry_id: str | None = None,
) -> dict[str, Any]:
    """Assist options for services that take a parent config entry.

    Resolution order:
    1. ``conversation_subentry_id`` when it names a conversation subentry
    2. ``conversation_entity_id`` (entity registry → that entity's
       ``config_subentry_id``) when ``hass`` is provided
    3. Otherwise the conversation subentry with the lexicographically lowest
       ``subentry_id`` (stable across restarts)
    4. Parent ``entry.options`` for pre-migration entries
    """
    if conversation_subentry_id:
        sub = entry.subentries.get(conversation_subentry_id)
        if sub is not None and sub.subentry_type == "conversation":
            return dict(sub.data)

    if conversation_entity_id and hass is not None:
        entity = er.async_get(hass).async_get(conversation_entity_id)
        if (
            entity is not None
            and entity.platform == DOMAIN
            and entity.config_entry_id == entry.entry_id
            and entity.config_subentry_id
        ):
            sub = entry.subentries.get(entity.config_subentry_id)
            if sub is not None and sub.subentry_type == "conversation":
                return dict(sub.data)

    convs = sorted(
        (
            sub
            for sub in entry.subentries.values()
            if sub.subentry_type == "conversation"
        ),
        key=lambda sub: sub.subentry_id,
    )
    if convs:
        return dict(convs[0].data)
    return dict(entry.options)


def _service_conversation_options(
    hass: HomeAssistant, entry: ConfigEntry, call: ServiceCall
) -> dict[str, Any]:
    """Resolve Assist options for a service call (optional subentry/entity)."""
    return conversation_options(
        entry,
        hass=hass,
        conversation_entity_id=call.data.get("conversation_entity"),
        conversation_subentry_id=call.data.get("conversation_subentry_id"),
    )


_SERVICE_CONVERSATION_SELECTORS = {
    vol.Optional("conversation_entity"): cv.entity_id,
    vol.Optional("conversation_subentry_id"): cv.string,
}


def _entry_client(entry: OpenAIConfigEntry) -> openai.AsyncClient:
    return entry.runtime_data


def _usage_tracker(hass: HomeAssistant, entry_id: str) -> UsageTracker | None:
    data = hass.data.get(DOMAIN, {}).get(entry_id)
    if not data:
        return None
    return data.get("usage")


async def _record_usage(
    hass: HomeAssistant,
    entry_id: str,
    *,
    model: str,
    prompt_tokens: int,
    completion_tokens: int,
    service: str,
    cached_tokens: int = 0,
) -> None:
    tracker = _usage_tracker(hass, entry_id)
    if tracker:
        await tracker.async_record(
            model=model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cached_tokens=cached_tokens,
            service=service,
        )


async def async_setup(hass: HomeAssistant, config: ConfigType) -> bool:
    """Set up Grok Conversation services (once)."""
    hass.data.setdefault(DOMAIN, {})

    async def render_image(call: ServiceCall) -> ServiceResponse:
        """Render an image with grok (optional reference image → edits)."""
        entry = _validate_config_entry(hass, call.data["config_entry"])
        client = _entry_client(entry)
        model = call.data.get("model") or entry.options.get(
            CONF_IMAGE_MODEL, RECOMMENDED_IMAGE_GENERATION_MODEL
        )
        response_format = call.data.get("response_format", "url")
        call_data = dict(call.data)
        raw_refs = call_data.pop("reference_images", None) or []
        if isinstance(raw_refs, str):
            raw_refs = [raw_refs]
        refs_list = list(raw_refs)
        if refs_list:
            require_edit_capable_model(model)
        reference_images = await async_resolve_reference_images(
            hass, refs_list, context=call.context
        )

        try:
            response: ImagesResponse = await async_generate_or_edit_image(
                client,
                model=model,
                call_data=call_data,
                reference_images=reference_images or None,
            )
        except openai.OpenAIError as err:
            LOGGER.debug(
                "Error generating image detail: %s", err, exc_info=True
            )
            raise HomeAssistantError(
                format_ha_error("Error generating image", err)
            ) from err

        result = format_images_response(
            response, model=model, response_format=response_format
        )
        await _record_usage(
            hass,
            entry.entry_id,
            model=model,
            prompt_tokens=0,
            completion_tokens=0,
            service="generate_image",
        )
        return result

    async def send_prompt(call: ServiceCall) -> ServiceResponse:
        """Send a prompt to Grok and return the response (supports images)."""
        entry = _validate_config_entry(hass, call.data["config_entry"])
        client = _entry_client(entry)
        assist = _service_conversation_options(hass, entry, call)

        content: list[dict[str, Any]] = [
            {"type": "text", "text": call.data[CONF_PROMPT]}
        ]

        has_images = False

        def append_files_to_content() -> None:
            nonlocal has_images
            for filename in call.data.get(CONF_FILENAMES, []):
                if not hass.config.is_allowed_path(filename):
                    raise HomeAssistantError(
                        f"Cannot read `{filename}`, no access to path; "
                        "`allowlist_external_dirs` may need to be adjusted in "
                        "`configuration.yaml`"
                    )
                if not Path(filename).exists():
                    raise HomeAssistantError(f"`{filename}` does not exist")
                mime_type, base64_file = encode_file(filename)
                if "image/" not in mime_type:
                    raise HomeAssistantError(
                        "Only images are supported by the xAI API, "
                        f"`{filename}` is not an image file"
                    )
                has_images = True
                content.append(
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:{mime_type};base64,{base64_file}",
                            "detail": "auto",
                        },
                    }
                )

        if call.data.get(CONF_FILENAMES):
            await hass.async_add_executor_job(append_files_to_content)

        if has_images:
            model = resolve_service_vision_model(call.data.get("model"), assist)
        else:
            model = call.data.get("model") or assist.get(
                CONF_CHAT_MODEL, RECOMMENDED_CHAT_MODEL
            )

        live_search = call.data.get(
            CONF_LIVE_SEARCH, assist.get(CONF_LIVE_SEARCH, LIVE_SEARCH_OFF)
        )
        show_citations = call.data.get(
            CONF_SHOW_CITATIONS,
            assist.get(CONF_SHOW_CITATIONS, True),
        )
        max_tokens = call.data.get(
            CONF_MAX_TOKENS, assist.get(CONF_MAX_TOKENS, RECOMMENDED_MAX_TOKENS)
        )
        temperature = call.data.get(
            CONF_TEMPERATURE,
            assist.get(CONF_TEMPERATURE, RECOMMENDED_TEMPERATURE),
        )
        top_p = call.data.get(CONF_TOP_P, assist.get(CONF_TOP_P, RECOMMENDED_TOP_P))
        reasoning_effort = call.data.get(
            CONF_REASONING_EFFORT, assist.get(CONF_REASONING_EFFORT)
        )

        messages: list[ChatCompletionMessageParam] = [
            {"role": "user", "content": content}  # type: ignore[typeddict-item]
        ]

        cached_tok = 0
        try:
            if live_search and live_search != LIVE_SEARCH_OFF and not has_images:
                text, p_tok, c_tok, cached_tok = await async_responses_completion(
                    client,
                    model=model,
                    messages=[{"role": "user", "content": call.data[CONF_PROMPT]}],
                    max_tokens=max_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    live_search=live_search,
                    show_citations=bool(show_citations),
                    reasoning_effort=reasoning_effort,
                    **search_filters_from_options(assist),
                )
            else:
                response = await async_chat_completion(
                    client,
                    model=model,
                    messages=messages,  # type: ignore[arg-type]
                    max_tokens=max_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    reasoning_effort=reasoning_effort,
                    user=call.context.user_id,
                )
                text = response.choices[0].message.content or ""
                p_tok, c_tok, cached_tok = extract_usage(response)
        except openai.OpenAIError as err:
            LOGGER.debug(
                "Error generating content detail: %s", err, exc_info=True
            )
            raise HomeAssistantError(
                format_ha_error("Error generating content", err)
            ) from err

        await _record_usage(
            hass,
            entry.entry_id,
            model=model,
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            cached_tokens=cached_tok,
            service="generate_content",
        )
        return {"text": text, "model": model, "prompt_tokens": p_tok, "completion_tokens": c_tok}

    async def ask_service(call: ServiceCall) -> ServiceResponse:
        """Stateless one-shot ask with optional live search overrides."""
        entry = _validate_config_entry(hass, call.data["config_entry"])
        client = _entry_client(entry)
        assist = _service_conversation_options(hass, entry, call)

        instructions = (call.data.get("instructions") or "").strip()
        input_data = (call.data.get("input_data") or "").strip()
        if not instructions or not input_data:
            raise ServiceValidationError("instructions and input_data are required")

        model = call.data.get("model") or assist.get(
            CONF_CHAT_MODEL, RECOMMENDED_CHAT_MODEL
        )
        max_tokens = call.data.get(
            CONF_MAX_TOKENS, assist.get(CONF_MAX_TOKENS, RECOMMENDED_MAX_TOKENS)
        )
        temperature = call.data.get(CONF_TEMPERATURE)
        top_p = call.data.get(CONF_TOP_P)
        reasoning_effort = call.data.get(CONF_REASONING_EFFORT)
        live_search = call.data.get(CONF_LIVE_SEARCH, LIVE_SEARCH_OFF)
        show_citations = call.data.get(CONF_SHOW_CITATIONS, True)
        location = call.data.get(CONF_LOCATION_CONTEXT) or assist.get(
            CONF_LOCATION_CONTEXT, ""
        )
        if location:
            instructions = f"{instructions}\n\nUser home location context: {location}"

        cached_tok = 0
        try:
            if live_search and live_search != LIVE_SEARCH_OFF:
                text, p_tok, c_tok, cached_tok = await async_responses_completion(
                    client,
                    model=model,
                    messages=[{"role": "user", "content": input_data}],
                    system_prompt=instructions,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    live_search=live_search,
                    show_citations=bool(show_citations),
                    reasoning_effort=reasoning_effort,
                    **search_filters_from_options(assist),
                )
            else:
                response = await async_chat_completion(
                    client,
                    model=model,
                    messages=[
                        {"role": "system", "content": instructions},
                        {"role": "user", "content": input_data},
                    ],
                    max_tokens=max_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    reasoning_effort=reasoning_effort,
                )
                text = response.choices[0].message.content or ""
                p_tok, c_tok, cached_tok = extract_usage(response)
        except openai.OpenAIError as err:
            LOGGER.debug("Error in ask service detail: %s", err, exc_info=True)
            raise HomeAssistantError(
                format_ha_error("Error in ask service", err)
            ) from err

        await _record_usage(
            hass,
            entry.entry_id,
            model=model,
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            cached_tokens=cached_tok,
            service="ask",
        )
        return {
            "status": "ok",
            "response_text": text,
            "model": model,
            "prompt_tokens": p_tok,
            "completion_tokens": c_tok,
        }

    async def photo_analysis(call: ServiceCall) -> ServiceResponse:
        """Analyze one or more images with Grok vision."""
        entry = _validate_config_entry(hass, call.data["config_entry"])
        client = _entry_client(entry)
        model = resolve_service_vision_model(
            call.data.get("model"),
            _service_conversation_options(hass, entry, call),
        )
        prompt = call.data["prompt"]
        images = call.data.get("images") or []
        if isinstance(images, str):
            images = [line.strip() for line in images.splitlines() if line.strip()]

        if not images:
            raise ServiceValidationError("At least one image path or URL is required")

        content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]

        def build_images() -> None:
            for image in images:
                url = image
                if isinstance(image, dict):
                    url = image.get("url") or image.get("path") or ""
                if not url:
                    continue
                parsed = urlparse(str(url))
                if parsed.scheme in ("http", "https"):
                    content.append(
                        {
                            "type": "image_url",
                            "image_url": {"url": str(url), "detail": "auto"},
                        }
                    )
                    continue
                path = str(url)
                if not hass.config.is_allowed_path(path):
                    raise HomeAssistantError(
                        f"Cannot read `{path}`, no access to path; "
                        "`allowlist_external_dirs` may need to be adjusted"
                    )
                if not Path(path).exists():
                    raise HomeAssistantError(f"`{path}` does not exist")
                mime_type, b64 = encode_file(path)
                if "image/" not in mime_type:
                    raise HomeAssistantError(f"`{path}` is not an image")
                content.append(
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:{mime_type};base64,{b64}",
                            "detail": "auto",
                        },
                    }
                )

        await hass.async_add_executor_job(build_images)
        if len(content) < 2:
            raise ServiceValidationError("No valid images provided")

        try:
            response = await async_chat_completion(
                client,
                model=model,
                messages=[{"role": "user", "content": content}],  # type: ignore[arg-type]
                max_tokens=call.data.get("max_tokens", 800),
                temperature=call.data.get(CONF_TEMPERATURE),
                top_p=call.data.get(CONF_TOP_P),
            )
            text = response.choices[0].message.content or ""
            p_tok, c_tok, cached_tok = extract_usage(response)
        except openai.OpenAIError as err:
            LOGGER.debug(
                "Error analyzing photo detail: %s", err, exc_info=True
            )
            raise HomeAssistantError(
                format_ha_error("Error analyzing photo", err)
            ) from err

        await _record_usage(
            hass,
            entry.entry_id,
            model=model,
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            cached_tokens=cached_tok,
            service="photo_analysis",
        )
        return {
            "status": "ok",
            "response_text": text,
            "model": model,
            "prompt_tokens": p_tok,
            "completion_tokens": c_tok,
        }

    async def query_image(call: ServiceCall) -> ServiceResponse:
        """Legacy query_image service (compat with photo_analysis)."""
        images_in = call.data.get("images", [])
        normalized: list[str] = []
        for img in images_in:
            if isinstance(img, dict):
                url = img.get("url") or img.get("path") or ""
                if url:
                    normalized.append(str(url))
            elif img:
                normalized.append(str(img))
        # Build a minimal namespace-like object for photo_analysis fields
        class _Data(dict):
            def get(self, key, default=None):  # noqa: ANN001
                return super().get(key, default)

            def __getitem__(self, key):  # noqa: ANN001
                return super().__getitem__(key)

        class _Call:
            def __init__(self, data):
                self.data = data
                self.context = call.context

        return await photo_analysis(
            _Call(  # type: ignore[arg-type]
                _Data(
                    {
                        "config_entry": call.data["config_entry"],
                        "prompt": call.data["prompt"],
                        "model": call.data.get("model"),
                        "max_tokens": call.data.get("max_tokens", 300),
                        "images": normalized,
                    }
                )
            )
        )

    async def clear_memory(call: ServiceCall) -> ServiceResponse:
        """Best-effort clear of conversation agent memory / chat logs."""
        entry = _validate_config_entry(hass, call.data["config_entry"])
        cleared = {"conversation_agent": False, "notes": []}
        try:
            # HA stores conversation history via conversation component; reload agent.
            await hass.config_entries.async_reload(entry.entry_id)
            cleared["conversation_agent"] = True
            cleared["notes"].append(
                "Reloaded integration to reset in-memory agent state. "
                "Home Assistant chat log history is managed by the conversation integration."
            )
        except Exception as err:  # noqa: BLE001
            LOGGER.debug(
                "Failed to clear memory detail: %s", err, exc_info=True
            )
            raise HomeAssistantError(
                format_ha_error("Failed to clear memory", err)
            ) from err
        return {"status": "ok", **cleared}

    async def reset_stats(call: ServiceCall) -> ServiceResponse:
        """Reset token usage counters."""
        entry = _validate_config_entry(hass, call.data["config_entry"])
        tracker = _usage_tracker(hass, entry.entry_id)
        if not tracker:
            raise HomeAssistantError("Usage tracker not available")
        await tracker.async_reset()
        return {"status": "ok", "message": "Usage statistics reset"}

    async def home_briefing(call: ServiceCall) -> ServiceResponse:
        """Competitive advantage: summarize current home state via Grok."""
        entry = _validate_config_entry(hass, call.data["config_entry"])
        client = _entry_client(entry)
        assist = _service_conversation_options(hass, entry, call)
        model = call.data.get("model") or assist.get(
            CONF_CHAT_MODEL, RECOMMENDED_CHAT_MODEL
        )

        domains = call.data.get("domains") or [
            "light",
            "climate",
            "lock",
            "cover",
            "alarm_control_panel",
            "binary_sensor",
            "sensor",
            "weather",
            "person",
        ]
        include_unavailable = bool(call.data.get("include_unavailable", False))
        max_entities = int(call.data.get("max_entities", 80))

        lines: list[str] = []
        count = 0
        for state in hass.states.async_all():
            domain = state.domain
            if domain not in domains:
                continue
            if not include_unavailable and state.state in (
                "unavailable",
                "unknown",
            ):
                continue
            # Prefer exposed-looking entities; skip noisy internals
            if state.entity_id.startswith(("sensor.date", "sensor.time")):
                continue
            friendly = state.attributes.get("friendly_name") or state.entity_id
            unit = state.attributes.get("unit_of_measurement")
            value = f"{state.state}{(' ' + unit) if unit else ''}"
            lines.append(f"- {friendly} ({state.entity_id}): {value}")
            count += 1
            if count >= max_entities:
                break

        location = assist.get(CONF_LOCATION_CONTEXT) or ""
        tz = str(hass.config.time_zone or "")
        focus = call.data.get("focus") or "Give a concise spoken home status briefing."
        system = (
            "You are Grok preparing a Home Assistant briefing. "
            "Be accurate, prioritize security (locks, doors, alarm), climate, "
            "and anything unusual. Keep it under 120 words unless asked otherwise."
        )
        if location:
            system += f" Home location: {location}."
        if tz:
            system += f" Timezone: {tz}."

        user_payload = f"{focus}\n\nCurrent entity snapshot:\n" + (
            "\n".join(lines) if lines else "(no matching entities)"
        )

        live_search = call.data.get(CONF_LIVE_SEARCH, LIVE_SEARCH_OFF)
        cached_tok = 0
        try:
            if live_search and live_search != LIVE_SEARCH_OFF:
                text, p_tok, c_tok, cached_tok = await async_responses_completion(
                    client,
                    model=model,
                    messages=[{"role": "user", "content": user_payload}],
                    system_prompt=system,
                    max_tokens=call.data.get(CONF_MAX_TOKENS, 500),
                    live_search=live_search,
                    show_citations=bool(call.data.get(CONF_SHOW_CITATIONS, False)),
                    **search_filters_from_options(assist),
                )
            else:
                response = await async_chat_completion(
                    client,
                    model=model,
                    messages=[
                        {"role": "system", "content": system},
                        {"role": "user", "content": user_payload},
                    ],
                    max_tokens=call.data.get(CONF_MAX_TOKENS, 500),
                    temperature=0.7,
                )
                text = response.choices[0].message.content or ""
                p_tok, c_tok, cached_tok = extract_usage(response)
        except openai.OpenAIError as err:
            LOGGER.debug(
                "Error generating home briefing detail: %s", err, exc_info=True
            )
            raise HomeAssistantError(
                format_ha_error("Error generating home briefing", err)
            ) from err

        await _record_usage(
            hass,
            entry.entry_id,
            model=model,
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            cached_tokens=cached_tok,
            service="home_briefing",
        )
        return {
            "status": "ok",
            "response_text": text,
            "entities_included": count,
            "model": model,
        }

    def _cfg_entry_selector() -> dict:
        return selector.ConfigEntrySelector({"integration": DOMAIN})

    hass.services.async_register(
        DOMAIN,
        SERVICE_GENERATE_CONTENT,
        send_prompt,
        schema=vol.Schema(
            {
                vol.Required("config_entry"): _cfg_entry_selector(),
                vol.Required(CONF_PROMPT): cv.string,
                vol.Optional(CONF_FILENAMES, default=[]): vol.All(
                    cv.ensure_list, [cv.string]
                ),
                vol.Optional("model"): cv.string,
                vol.Optional(CONF_MAX_TOKENS): cv.positive_int,
                vol.Optional(CONF_TEMPERATURE): vol.Coerce(float),
                vol.Optional(CONF_TOP_P): vol.Coerce(float),
                vol.Optional(CONF_REASONING_EFFORT): cv.string,
                vol.Optional(CONF_LIVE_SEARCH): cv.string,
                vol.Optional(CONF_SHOW_CITATIONS): cv.boolean,
                **_SERVICE_CONVERSATION_SELECTORS,
            }
        ),
        supports_response=SupportsResponse.ONLY,
    )

    hass.services.async_register(
        DOMAIN,
        SERVICE_GENERATE_IMAGE,
        render_image,
        schema=vol.Schema(
            {
                vol.Required("config_entry"): _cfg_entry_selector(),
                vol.Required(CONF_PROMPT): cv.string,
                vol.Optional("model"): cv.string,
                vol.Optional("aspect_ratio"): vol.In(IMAGE_ASPECT_RATIOS),
                vol.Optional("resolution"): vol.In(IMAGE_RESOLUTIONS),
                vol.Optional("quality"): vol.In(IMAGE_QUALITIES),
                vol.Optional("n", default=1): vol.All(
                    vol.Coerce(int), vol.Range(min=1, max=10)
                ),
                vol.Optional("response_format", default="url"): vol.In(
                    IMAGE_RESPONSE_FORMATS
                ),
                vol.Optional("reference_images"): vol.All(
                    cv.ensure_list, [cv.string]
                ),
                # Deprecated — still validated so existing automations work
                vol.Optional("size"): vol.In(IMAGE_SIZES),
                vol.Optional("style"): vol.In(IMAGE_STYLES),
            }
        ),
        supports_response=SupportsResponse.ONLY,
    )

    hass.services.async_register(
        DOMAIN,
        SERVICE_ASK,
        ask_service,
        schema=vol.Schema(
            {
                vol.Required("config_entry"): _cfg_entry_selector(),
                vol.Required("instructions"): cv.string,
                vol.Required("input_data"): cv.string,
                vol.Optional("model"): cv.string,
                vol.Optional(CONF_MAX_TOKENS): cv.positive_int,
                vol.Optional(CONF_TEMPERATURE): vol.Coerce(float),
                vol.Optional(CONF_TOP_P): vol.Coerce(float),
                vol.Optional(CONF_REASONING_EFFORT): cv.string,
                vol.Optional(CONF_LIVE_SEARCH, default=LIVE_SEARCH_OFF): cv.string,
                vol.Optional(CONF_SHOW_CITATIONS, default=True): cv.boolean,
                vol.Optional(CONF_LOCATION_CONTEXT): cv.string,
                **_SERVICE_CONVERSATION_SELECTORS,
            }
        ),
        supports_response=SupportsResponse.ONLY,
    )

    hass.services.async_register(
        DOMAIN,
        SERVICE_PHOTO_ANALYSIS,
        photo_analysis,
        schema=vol.Schema(
            {
                vol.Required("config_entry"): _cfg_entry_selector(),
                vol.Required("prompt"): cv.string,
                vol.Required("images"): vol.Any(cv.string, [cv.string], [dict]),
                vol.Optional("model"): cv.string,
                vol.Optional("max_tokens", default=800): cv.positive_int,
                vol.Optional(CONF_TEMPERATURE): vol.Coerce(float),
                vol.Optional(CONF_TOP_P): vol.Coerce(float),
                **_SERVICE_CONVERSATION_SELECTORS,
            }
        ),
        supports_response=SupportsResponse.ONLY,
    )

    hass.services.async_register(
        DOMAIN,
        SERVICE_QUERY_IMAGE,
        query_image,
        schema=vol.Schema(
            {
                vol.Required("config_entry"): _cfg_entry_selector(),
                vol.Required("prompt"): cv.string,
                vol.Required("images"): vol.All(cv.ensure_list, [vol.Any(cv.string, dict)]),
                vol.Optional("model"): cv.string,
                vol.Optional("max_tokens", default=300): cv.positive_int,
                **_SERVICE_CONVERSATION_SELECTORS,
            }
        ),
        supports_response=SupportsResponse.ONLY,
    )

    hass.services.async_register(
        DOMAIN,
        SERVICE_CLEAR_MEMORY,
        clear_memory,
        schema=vol.Schema({vol.Required("config_entry"): _cfg_entry_selector()}),
        supports_response=SupportsResponse.ONLY,
    )

    hass.services.async_register(
        DOMAIN,
        SERVICE_RESET_STATS,
        reset_stats,
        schema=vol.Schema({vol.Required("config_entry"): _cfg_entry_selector()}),
        supports_response=SupportsResponse.ONLY,
    )

    hass.services.async_register(
        DOMAIN,
        SERVICE_HOME_BRIEFING,
        home_briefing,
        schema=vol.Schema(
            {
                vol.Required("config_entry"): _cfg_entry_selector(),
                vol.Optional("focus"): cv.string,
                vol.Optional("domains"): vol.All(cv.ensure_list, [cv.string]),
                vol.Optional("max_entities", default=80): cv.positive_int,
                vol.Optional("include_unavailable", default=False): cv.boolean,
                vol.Optional("model"): cv.string,
                vol.Optional(CONF_MAX_TOKENS): cv.positive_int,
                vol.Optional(CONF_LIVE_SEARCH): cv.string,
                vol.Optional(CONF_SHOW_CITATIONS): cv.boolean,
                **_SERVICE_CONVERSATION_SELECTORS,
            }
        ),
        supports_response=SupportsResponse.ONLY,
    )

    return True


async def async_setup_entry(hass: HomeAssistant, entry: OpenAIConfigEntry) -> bool:
    """Set up Grok Conversation from a config entry."""
    client = openai.AsyncOpenAI(
        api_key=entry.data[CONF_API_KEY],
        base_url="https://api.x.ai/v1",
        # Legacy HTTPX clients are supported at runtime only (openai 3.x / HTTPX2).
        http_client=cast(Any, get_async_client(hass)),
    )

    # Cache current platform data which gets added to each request (caching done by library)
    _ = await hass.async_add_executor_job(client.platform_headers)

    try:
        # AsyncOpenAI.models.list must be awaited; running it via an executor
        # only returns a coroutine and never sends the request.
        await client.models.list(timeout=10.0)
    except openai.OpenAIError as err:
        # xAI may reject keys with 401, 403, or 400 invalid-argument
        # ("Incorrect API key provided") — classify those as auth failures.
        if is_xai_auth_error(err):
            LOGGER.error("Invalid API key: %s", type(err).__name__)
            raise ConfigEntryAuthFailed(err) from err
        raise ConfigEntryNotReady(err) from err

    entry.runtime_data = client

    tracker = UsageTracker(hass, entry.entry_id)
    await tracker.async_load()

    # Probe Voice API (TTS/STT) — conversation still works if voice is denied
    session = async_get_clientsession(hass)
    voice_ok, voice_detail = await async_validate_voice_access(
        session, entry.data[CONF_API_KEY]
    )
    if voice_ok:
        LOGGER.info("xAI Voice API OK")
        LOGGER.debug("xAI Voice API OK detail: %s", voice_detail)
    else:
        LOGGER.warning(
            "xAI Voice API not available for this key — TTS/STT engines "
            "may fail until voice is enabled on the key"
        )
        LOGGER.debug("xAI Voice API probe detail: %s", voice_detail)

    from .response_memory import ResponseMemoryStore

    hass.data.setdefault(DOMAIN, {})[entry.entry_id] = {
        "client": client,
        "usage": tracker,
        "response_memory": ResponseMemoryStore(),
        "voice_ok": voice_ok,
        "voice_detail": voice_detail,
    }

    await hass.config_entries.async_forward_entry_setups(entry, PLATFORMS)
    entry.async_on_unload(entry.add_update_listener(async_reload_entry))
    return True


async def async_reload_entry(hass: HomeAssistant, entry: ConfigEntry) -> None:
    """Reload when options change."""
    await hass.config_entries.async_reload(entry.entry_id)


async def async_unload_entry(hass: HomeAssistant, entry: ConfigEntry) -> bool:
    """Unload Grok."""
    unload_ok = await hass.config_entries.async_unload_platforms(entry, PLATFORMS)
    if unload_ok:
        hass.data.get(DOMAIN, {}).pop(entry.entry_id, None)
    return unload_ok


def _add_ai_task_subentry(hass: HomeAssistant, entry: ConfigEntry) -> None:
    """Add default AI Task subentry when missing."""
    if any(
        sub.subentry_type == "ai_task_data" for sub in entry.subentries.values()
    ):
        return
    hass.config_entries.async_add_subentry(
        entry,
        ConfigSubentry(
            data=MappingProxyType(dict(RECOMMENDED_AI_TASK_OPTIONS)),
            subentry_type="ai_task_data",
            title=DEFAULT_AI_TASK_NAME,
            unique_id=None,
        ),
    )


def _add_conversation_subentry(
    hass: HomeAssistant, entry: ConfigEntry
) -> ConfigSubentry | None:
    """Add conversation subentry from parent options when missing.

    Returns the new subentry, or None when one already existed.
    """
    existing = next(
        (
            sub
            for sub in entry.subentries.values()
            if sub.subentry_type == "conversation"
        ),
        None,
    )
    if existing is not None:
        return None

    data = extract_conversation_options(entry.options)
    subentry = ConfigSubentry(
        data=MappingProxyType(data),
        subentry_type="conversation",
        title=entry.title or DEFAULT_CONVERSATION_NAME,
        unique_id=None,
    )
    hass.config_entries.async_add_subentry(entry, subentry)
    return subentry


def _migrate_conversation_entity_unique_id(
    hass: HomeAssistant, entry: ConfigEntry, subentry: ConfigSubentry
) -> None:
    """Point the conversation entity at the subentry without changing entity_id.

    Also rewrites the existing service device identifiers to the subentry id
    (core Google/OpenAI style) so area / name_by_user / labels stay with the
    conversation agent. TTS/STT/sensors keep unique_ids keyed by
    ``entry.entry_id`` and attach to a new parent device on next setup.
    """
    entity_registry = er.async_get(hass)
    conversation_entity_id = entity_registry.async_get_entity_id(
        "conversation", DOMAIN, entry.entry_id
    )
    if conversation_entity_id is not None:
        entity_registry.async_update_entity(
            conversation_entity_id,
            config_entry_id=entry.entry_id,
            config_subentry_id=subentry.subentry_id,
            new_unique_id=subentry.subentry_id,
        )

    device_registry = dr.async_get(hass)
    # Prefer the HA 2026.10+ lookup when present; fall back for 2026.7.
    get_by_identifier = getattr(
        device_registry, "async_get_device_by_identifier", None
    )
    if get_by_identifier is not None:
        device = get_by_identifier((DOMAIN, entry.entry_id), entry.entry_id)
    else:
        device = device_registry.async_get_device(
            identifiers={(DOMAIN, entry.entry_id)}
        )
    if device is None:
        return

    # Skip when the conversation device already owns the subentry identifier
    # (e.g. a prior remint) or another device collides — never leave migration
    # stuck at minor 3 with MIGRATION_ERROR.
    try:
        # HA 2026.10+ replaced add/remove_config_subentry_id with new_config_*_id.
        update_params = inspect.signature(
            device_registry.async_update_device
        ).parameters
        if "new_config_subentry_id" in update_params:
            device_registry.async_update_device(
                device.id,
                new_identifiers={(DOMAIN, subentry.subentry_id)},
                new_config_entry_id=entry.entry_id,
                new_config_subentry_id=subentry.subentry_id,
            )
        else:
            # HA 2026.7: retarget identifiers, then swap parent (None) for subentry.
            device_registry.async_update_device(
                device.id,
                new_identifiers={(DOMAIN, subentry.subentry_id)},
                add_config_entry_id=entry.entry_id,
                add_config_subentry_id=subentry.subentry_id,
            )
            device_registry.async_update_device(
                device.id,
                remove_config_entry_id=entry.entry_id,
                remove_config_subentry_id=None,
            )
    except dr.DeviceIdentifierCollisionError:
        LOGGER.debug(
            "Skipping device identifier rewrite for entry %s: "
            "(%s, %s) already in use",
            entry.entry_id,
            DOMAIN,
            subentry.subentry_id,
        )


def _migrate_retired_model_keys(data: dict[str, Any]) -> list[tuple[str, str, str]]:
    """Rewrite retired model ids in an options/subentry dict.

    Returns list of (key, old, new) replacements applied.
    """
    replacements: list[tuple[str, str, str]] = []
    key_map = (
        (CONF_VISION_MODEL, RECOMMENDED_VISION_MODEL, RETIRED_VISION_MODELS),
        (CONF_FAST_MODEL, RECOMMENDED_FAST_MODEL, RETIRED_CHAT_MODELS),
        (CONF_FALLBACK_MODEL, RECOMMENDED_FALLBACK_MODEL, RETIRED_CHAT_MODELS),
        (CONF_CHAT_MODEL, RECOMMENDED_CHAT_MODEL, RETIRED_CHAT_MODELS),
    )
    for key, recommended, retired in key_map:
        current = data.get(key)
        if current in retired:
            data[key] = recommended
            replacements.append((key, str(current), recommended))
    return replacements


async def async_migrate_entry(hass: HomeAssistant, entry: ConfigEntry) -> bool:
    """Migrate config entry (AI Task + conversation subentries + retired models)."""
    LOGGER.debug(
        "Migrating %s from version %s.%s",
        entry.entry_id,
        entry.version,
        entry.minor_version,
    )

    if entry.version > 1:
        return False

    if entry.version == 1 and entry.minor_version < 2:
        _add_ai_task_subentry(hass, entry)
        hass.config_entries.async_update_entry(entry, minor_version=2)

    if entry.version == 1 and entry.minor_version < 3:
        options = dict(entry.options)
        update_kwargs: dict[str, Any] = {"minor_version": 3}
        for key, old, new in _migrate_retired_model_keys(options):
            update_kwargs["options"] = options
            LOGGER.info(
                "Migrated retired %s '%s' → '%s' for entry %s",
                key,
                old,
                new,
                entry.entry_id,
            )

        # Rewrite retired ids on conversation + ai_task_data subentries.
        for subentry in entry.subentries.values():
            if subentry.subentry_type not in ("conversation", "ai_task_data"):
                continue
            data = dict(subentry.data)
            changes = _migrate_retired_model_keys(data)
            if not changes:
                continue
            hass.config_entries.async_update_subentry(entry, subentry, data=data)
            for key, old, new in changes:
                LOGGER.info(
                    "Migrated retired %s '%s' → '%s' for subentry %s (%s)",
                    key,
                    old,
                    new,
                    subentry.subentry_id,
                    subentry.subentry_type,
                )

        hass.config_entries.async_update_entry(entry, **update_kwargs)

    if entry.version == 1 and entry.minor_version < 4:
        created = _add_conversation_subentry(hass, entry)
        # Prefer the just-created subentry; otherwise the existing one.
        conv_sub = created or next(
            (
                sub
                for sub in entry.subentries.values()
                if sub.subentry_type == "conversation"
            ),
            None,
        )
        if conv_sub is not None:
            data = dict(conv_sub.data)
            changed = False
            if created is None:
                # Copy Assist keys still on the parent that the subentry lacks
                # (e.g. remapped vision_model after minor 3).
                for key, value in extract_conversation_options(entry.options).items():
                    if key not in data:
                        data[key] = value
                        changed = True
            if _migrate_retired_model_keys(data):
                changed = True
            if changed:
                hass.config_entries.async_update_subentry(entry, conv_sub, data=data)
            # Always remint the conversation unique_id while still on minor < 4,
            # even when the subentry was created by a previous interrupted run.
            # The helper is a no-op if no entity still uses entry.entry_id.
            _migrate_conversation_entity_unique_id(hass, entry, conv_sub)

        parent_options = extract_parent_options(entry.options)
        update_kwargs: dict[str, Any] = {
            "options": parent_options,
            "minor_version": 4,
        }
        # Stamp a stable unique_id so new config flows can abort on duplicate keys.
        # Skip when another entry already owns this unique_id (legacy duplicates).
        if not entry.unique_id and CONF_API_KEY in entry.data:
            candidate = api_key_unique_id(str(entry.data[CONF_API_KEY]))
            conflict = any(
                other.entry_id != entry.entry_id and other.unique_id == candidate
                for other in hass.config_entries.async_entries(DOMAIN)
            )
            if not conflict:
                update_kwargs["unique_id"] = candidate
        hass.config_entries.async_update_entry(entry, **update_kwargs)

    LOGGER.debug(
        "Migration to version %s.%s successful",
        entry.version,
        entry.minor_version,
    )
    return True
