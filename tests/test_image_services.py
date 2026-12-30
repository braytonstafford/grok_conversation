"""Acceptance tests for generate_image + vision model fixes (#35)."""

from __future__ import annotations

from contextlib import ExitStack, contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import openai
import pytest
from homeassistant.config_entries import ConfigEntryState
from homeassistant.const import CONF_API_KEY
from homeassistant.core import HomeAssistant
from homeassistant.data_entry_flow import FlowResultType
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers import entity_registry as er
from homeassistant.setup import async_setup_component
from ha_testing import MockConfigEntry

from custom_components.grok_conversation import (
    _DEPRECATED_FIELD_WARNED,
    _read_path_bytes,
    _stat_and_read_path,
    async_migrate_entry,
    build_image_edit_body,
    build_image_generate_kwargs,
    format_images_response,
    model_supports_image_edit,
    model_supports_image_quality,
    reference_image_data_uri,
    resolve_service_vision_model,
    sniff_image_mime,
    validate_reference_image_bytes,
)
from custom_components.grok_conversation.config_flow import RECOMMENDED_OPTIONS
from custom_components.grok_conversation.const import (
    CONF_CHAT_MODEL,
    CONF_FALLBACK_MODEL,
    CONF_FAST_MODEL,
    CONF_IMAGE_MODEL,
    CONF_PROMPT,
    CONF_RECOMMENDED,
    CONF_VISION_MODEL,
    DOMAIN,
    IMAGE_EDIT_MAX_BYTES,
    IMAGE_EDIT_MAX_IMAGES,
    IMAGE_EDIT_MAX_TOTAL_BYTES,
    RECOMMENDED_AI_TASK_OPTIONS,
    RECOMMENDED_CHAT_MODEL,
    RECOMMENDED_FALLBACK_MODEL,
    RECOMMENDED_FAST_MODEL,
    RECOMMENDED_IMAGE_GENERATION_MODEL,
    RECOMMENDED_VISION_MODEL,
    RETIRED_CHAT_MODELS,
    RETIRED_VISION_MODELS,
    SERVICE_GENERATE_CONTENT,
    SERVICE_GENERATE_IMAGE,
    SERVICE_PHOTO_ANALYSIS,
    SERVICE_QUERY_IMAGE,
    _RETIRED_CHAT_WARNED,
)

# Minimal magic-byte payloads for sniffing tests (not full images).
_PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 8
_JPEG = b"\xff\xd8\xff\xd9"
_WEBP = b"RIFF\x08\x00\x00\x00WEBP"


@pytest.fixture(autouse=True)
def _reset_deprecation_flags() -> None:
    """Reset one-shot warning flags between tests."""
    _DEPRECATED_FIELD_WARNED.clear()
    _RETIRED_CHAT_WARNED.clear()
    import custom_components.grok_conversation as mod

    mod._RETIRED_VISION_WARNED = False
    mod._QUALITY_UNSUPPORTED_WARNED = False


def _image_item(*, url=None, b64_json=None, mime_type=None, revised_prompt=None):
    return SimpleNamespace(
        url=url,
        b64_json=b64_json,
        mime_type=mime_type,
        revised_prompt=revised_prompt,
    )


def test_build_kwargs_prompt_only_sends_defaults() -> None:
    """Prompt-only call sends n=1 + response_format=url, no size/style/quality."""
    kwargs = build_image_generate_kwargs({CONF_PROMPT: "a cat"}, "grok-imagine-image")
    assert kwargs == {
        "model": "grok-imagine-image",
        "prompt": "a cat",
        "n": 1,
        "response_format": "url",
    }
    assert "extra_body" not in kwargs
    assert "size" not in kwargs
    assert "style" not in kwargs
    assert "quality" not in kwargs


@pytest.mark.parametrize(
    "model",
    [
        "grok-imagine-image-2.0",
        "GROK-IMAGINE-IMAGE-2.0",
        "  grok-imagine-image-2.0  ",
        "grok-imagine-image-2.0-latest",
        "grok-imagine-image-quality",
        "grok-imagine-image-quality-latest",
    ],
)
def test_model_supports_image_edit_documented(model: str) -> None:
    """Edit-capable models match documented /v1/images/edits examples."""
    assert model_supports_image_edit(model)


@pytest.mark.parametrize(
    "model",
    [
        "grok-imagine-image",
        "grok-imagine-image-2",
        "grok-imagine-image-2.0x",
        "custom-image-model",
        "",
        None,
    ],
)
def test_model_supports_image_edit_undocumented(model: str | None) -> None:
    """Base / unknown imagine models are not treated as edit-capable."""
    assert not model_supports_image_edit(model)


def test_validate_reference_image_sniffs_magic_bytes() -> None:
    """JPEG/PNG/WebP are detected from content, not the declared type."""
    assert sniff_image_mime(_PNG) == "image/png"
    assert sniff_image_mime(_JPEG) == "image/jpeg"
    assert sniff_image_mime(_WEBP) == "image/webp"
    assert validate_reference_image_bytes(_PNG, "image/gif") == "image/png"
    assert validate_reference_image_bytes(_JPEG) == "image/jpeg"
    assert validate_reference_image_bytes(_WEBP, "image/webp") == "image/webp"


def test_validate_reference_image_rejects_bad_type_and_size() -> None:
    """Unrecognized content / empty / oversize raise clear HomeAssistantError."""
    with pytest.raises(HomeAssistantError, match="JPEG, PNG, or WebP"):
        validate_reference_image_bytes(b"GIF89a", "image/gif")
    with pytest.raises(HomeAssistantError, match="unrecognized"):
        validate_reference_image_bytes(b"not-an-image", "image/png")
    with pytest.raises(HomeAssistantError, match="empty"):
        validate_reference_image_bytes(b"", "image/png")
    with pytest.raises(HomeAssistantError, match="10 MB"):
        validate_reference_image_bytes(
            b"\x89PNG\r\n\x1a\n" + b"x" * IMAGE_EDIT_MAX_BYTES, "image/png"
        )


def test_stat_and_read_rejects_oversize_before_read(tmp_path, monkeypatch) -> None:
    """Oversize files fail on ``stat``; ``read_bytes`` is never called."""
    big = tmp_path / "big.png"
    # Sparse/truncated file larger than the per-image cap.
    with big.open("wb") as handle:
        handle.truncate(IMAGE_EDIT_MAX_BYTES + 1)

    read_calls: list[Path] = []

    def _spy_read(path: Path) -> bytes:
        read_calls.append(path)
        return _PNG

    monkeypatch.setattr(
        "custom_components.grok_conversation._read_path_bytes", _spy_read
    )
    with pytest.raises(HomeAssistantError, match="10 MB"):
        _stat_and_read_path(big)
    assert read_calls == []


def test_stat_and_read_rejects_empty_on_disk_before_read(
    tmp_path, monkeypatch
) -> None:
    """Empty on-disk files fail on ``stat`` size; ``read_bytes`` is never called."""
    empty = tmp_path / "empty.png"
    empty.write_bytes(b"")

    read_calls: list[Path] = []

    def _spy_read(path: Path) -> bytes:
        read_calls.append(path)
        return b""

    monkeypatch.setattr(
        "custom_components.grok_conversation._read_path_bytes", _spy_read
    )
    with pytest.raises(HomeAssistantError, match="empty"):
        _stat_and_read_path(empty)
    assert read_calls == []


def test_build_image_edit_body_single_and_multi() -> None:
    """Single ref → image; multi → images; payload shape matches xAI JSON edits."""
    one = reference_image_data_uri(_PNG)
    body = build_image_edit_body(
        {CONF_PROMPT: "sketch this", "n": 2, "response_format": "b64_json"},
        "grok-imagine-image-2.0",
        [one],
    )
    assert body["model"] == "grok-imagine-image-2.0"
    assert body["prompt"] == "sketch this"
    assert body["n"] == 2
    assert body["response_format"] == "b64_json"
    assert body["image"] == one
    assert "images" not in body
    assert one["url"].startswith("data:image/png;base64,")
    assert one["type"] == "image_url"

    two = [
        reference_image_data_uri(_JPEG),
        {"url": "https://example.com/b.png", "type": "image_url"},
    ]
    body2 = build_image_edit_body(
        {CONF_PROMPT: "merge", "aspect_ratio": "3:2"},
        "grok-imagine-image-2.0",
        two,
    )
    assert "image" not in body2
    assert body2["images"] == two
    assert body2["aspect_ratio"] == "3:2"


def test_build_image_edit_body_rejects_unsupported_model_and_count() -> None:
    """Unsupported model / too many refs raise before any API call."""
    ref = reference_image_data_uri(_PNG)
    with pytest.raises(HomeAssistantError, match="does not support image editing"):
        build_image_edit_body(
            {CONF_PROMPT: "x"}, "grok-imagine-image", [ref]
        )
    with pytest.raises(HomeAssistantError, match=str(IMAGE_EDIT_MAX_IMAGES)):
        build_image_edit_body(
            {CONF_PROMPT: "x"},
            "grok-imagine-image-2.0",
            [ref] * (IMAGE_EDIT_MAX_IMAGES + 1),
        )


def test_build_kwargs_forwards_documented_params() -> None:
    """aspect_ratio, resolution, quality=medium, n=3 go to the API on 2.0."""
    kwargs = build_image_generate_kwargs(
        {
            CONF_PROMPT: "a dog",
            "aspect_ratio": "16:9",
            "resolution": "2k",
            "quality": "medium",
            "n": 3,
            "response_format": "url",
        },
        "grok-imagine-image-2.0",
    )
    assert kwargs["n"] == 3
    assert kwargs["response_format"] == "url"
    assert kwargs["extra_body"] == {
        "aspect_ratio": "16:9",
        "resolution": "2k",
        "quality": "medium",
    }


@pytest.mark.parametrize(
    "model",
    [
        "grok-imagine-image-2.0",
        "GROK-IMAGINE-IMAGE-2.0",
        "  grok-imagine-image-2.0  ",
        "grok-imagine-image-2.0-latest",
        "grok-imagine-image-2.0-20260301",
    ],
)
@pytest.mark.parametrize("quality", ["low", "medium", "auto"])
def test_build_kwargs_quality_sent_for_imagine_2_0(model: str, quality: str) -> None:
    """Documented quality is forwarded only for grok-imagine-image-2.0 aliases."""
    assert model_supports_image_quality(model)
    kwargs = build_image_generate_kwargs(
        {CONF_PROMPT: "q", "quality": quality},
        model,
    )
    assert kwargs["extra_body"]["quality"] == quality


@pytest.mark.parametrize(
    "model",
    [
        "grok-imagine-image",
        "grok-imagine-image-quality",
        "GROK-IMAGINE-IMAGE",
        "custom-image-model",
        RECOMMENDED_IMAGE_GENERATION_MODEL,
    ],
)
@pytest.mark.parametrize("quality", ["low", "medium", "auto"])
def test_build_kwargs_quality_dropped_for_non_2_0(
    model: str, quality: str, caplog: pytest.LogCaptureFixture
) -> None:
    """quality is ignored (with one warning) for models that are not 2.0."""
    assert not model_supports_image_quality(model)
    with caplog.at_level("WARNING"):
        kwargs = build_image_generate_kwargs(
            {
                CONF_PROMPT: "q",
                "quality": quality,
                "aspect_ratio": "1:1",
            },
            model,
        )
    assert "quality" not in kwargs.get("extra_body", {})
    assert kwargs.get("extra_body") == {"aspect_ratio": "1:1"}
    assert "only supported for grok-imagine-image-2.0" in caplog.text


def test_build_kwargs_legacy_size_style_quality(caplog: pytest.LogCaptureFixture) -> None:
    """Legacy size/style/quality validate; only mapped aspect_ratio is sent."""
    import logging

    with caplog.at_level(logging.DEBUG):
        kwargs = build_image_generate_kwargs(
            {
                CONF_PROMPT: "sunset",
                "size": "1792x1024",
                "style": "natural",
                "quality": "hd",
            },
            "grok-imagine-image",
        )
    assert kwargs["extra_body"] == {"aspect_ratio": "16:9"}
    assert "quality" not in kwargs["extra_body"]
    assert "size" not in kwargs
    assert "style" not in kwargs
    warning_text = "\n".join(
        record.getMessage()
        for record in caplog.records
        if record.levelno >= logging.WARNING
    )
    debug_text = "\n".join(
        record.getMessage()
        for record in caplog.records
        if record.levelno == logging.DEBUG
    )
    assert "size" in warning_text and "deprecated" in warning_text
    assert "style" in warning_text and "deprecated" in warning_text
    assert "quality" in warning_text and "deprecated" in warning_text
    # Raw deprecated values stay off WARNING+ (#91 SF2).
    assert "1792x1024" not in warning_text
    assert "hd" not in warning_text
    assert "1792x1024" in debug_text
    assert "hd" in debug_text


def test_format_images_url_response() -> None:
    """url format returns top-level url + images list."""
    response = SimpleNamespace(
        data=[
            _image_item(url="https://example.com/a.png", mime_type="image/png"),
            _image_item(url="https://example.com/b.png"),
        ]
    )
    result = format_images_response(
        response, model="grok-imagine-image", response_format="url"
    )
    assert result["url"] == "https://example.com/a.png"
    assert result["model"] == "grok-imagine-image"
    assert result["images"] == [
        {"url": "https://example.com/a.png", "mime_type": "image/png"},
        {"url": "https://example.com/b.png"},
    ]
    assert "revised_prompt" not in result


def test_format_images_b64_response() -> None:
    """b64_json format returns images[].b64_json and no top-level url."""
    response = SimpleNamespace(
        data=[_image_item(b64_json="abc123", mime_type="image/jpeg")]
    )
    result = format_images_response(
        response, model="grok-imagine-image", response_format="b64_json"
    )
    assert "url" not in result
    assert result["images"] == [{"b64_json": "abc123", "mime_type": "image/jpeg"}]


def test_format_images_empty_raises() -> None:
    """Empty data raises HomeAssistantError."""
    with pytest.raises(HomeAssistantError, match="empty data"):
        format_images_response(
            SimpleNamespace(data=[]),
            model="grok-imagine-image",
            response_format="url",
        )


def test_format_images_missing_payload_raises() -> None:
    """Missing url and b64_json raises HomeAssistantError."""
    with pytest.raises(HomeAssistantError, match="missing url"):
        format_images_response(
            SimpleNamespace(data=[_image_item()]),
            model="grok-imagine-image",
            response_format="url",
        )


def test_resolve_vision_model_defaults() -> None:
    """No override → prefer chat model when it supports images (#36)."""
    assert resolve_service_vision_model(None, {}) == RECOMMENDED_CHAT_MODEL
    assert RECOMMENDED_VISION_MODEL == "grok-4.3"
    assert (
        resolve_service_vision_model(
            None,
            {CONF_CHAT_MODEL: "grok-4.6", CONF_VISION_MODEL: "grok-4.3"},
        )
        == "grok-4.6"
    )
    assert (
        resolve_service_vision_model(
            None,
            {CONF_CHAT_MODEL: "text-only-custom", CONF_VISION_MODEL: "grok-4.5"},
        )
        == "grok-4.5"
    )
    assert resolve_service_vision_model("grok-4.5", {}) == "grok-4.5"


def test_resolve_vision_model_remaps_retired(caplog: pytest.LogCaptureFixture) -> None:
    """Per-call retired id remaps to recommended with one warning."""
    with caplog.at_level("WARNING"):
        assert (
            resolve_service_vision_model("grok-2-vision-1212", {})
            == RECOMMENDED_VISION_MODEL
        )
        assert (
            resolve_service_vision_model("grok-2-vision-latest", {})
            == RECOMMENDED_VISION_MODEL
        )
    assert caplog.text.count("retired") == 1
    assert RETIRED_VISION_MODELS == {
        "grok-2-vision-1212",
        "grok-2-vision",
        "grok-2-vision-latest",
        "grok-vision-beta",
    }


async def test_generate_image_service_call(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_openai_client: MagicMock,
) -> None:
    """Service call with prompt only hits images.generate correctly."""
    mock_openai_client.images = MagicMock()
    mock_openai_client.images.generate = AsyncMock(
        return_value=SimpleNamespace(
            data=[_image_item(url="https://cdn.example/img.png", mime_type="image/png")]
        )
    )

    response = await hass.services.async_call(
        DOMAIN,
        SERVICE_GENERATE_IMAGE,
        {
            "config_entry": mock_config_entry.entry_id,
            CONF_PROMPT: "a lighthouse",
        },
        blocking=True,
        return_response=True,
    )

    mock_openai_client.images.generate.assert_awaited_once()
    kwargs = mock_openai_client.images.generate.await_args.kwargs
    assert kwargs["prompt"] == "a lighthouse"
    assert kwargs["n"] == 1
    assert kwargs["response_format"] == "url"
    assert "size" not in kwargs
    assert "style" not in kwargs
    assert "quality" not in kwargs
    assert "extra_body" not in kwargs
    assert response["url"] == "https://cdn.example/img.png"
    assert response["images"][0]["url"] == "https://cdn.example/img.png"


async def test_generate_image_b64_and_params(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_openai_client: MagicMock,
) -> None:
    """Documented extras are forwarded via extra_body on 2.0; b64 has no url."""
    mock_openai_client.images = MagicMock()
    mock_openai_client.images.generate = AsyncMock(
        return_value=SimpleNamespace(
            data=[_image_item(b64_json="Zm9v", mime_type="image/png")]
        )
    )

    response = await hass.services.async_call(
        DOMAIN,
        SERVICE_GENERATE_IMAGE,
        {
            "config_entry": mock_config_entry.entry_id,
            CONF_PROMPT: "abstract art",
            "model": "grok-imagine-image-2.0",
            "aspect_ratio": "9:16",
            "resolution": "2k",
            "quality": "medium",
            "n": 2,
            "response_format": "b64_json",
        },
        blocking=True,
        return_response=True,
    )

    kwargs = mock_openai_client.images.generate.await_args.kwargs
    assert kwargs["model"] == "grok-imagine-image-2.0"
    assert kwargs["n"] == 2
    assert kwargs["response_format"] == "b64_json"
    assert kwargs["extra_body"] == {
        "aspect_ratio": "9:16",
        "resolution": "2k",
        "quality": "medium",
    }
    assert "url" not in response
    assert response["images"][0]["b64_json"] == "Zm9v"


async def test_generate_image_quality_dropped_for_default_model(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_openai_client: MagicMock,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Default grok-imagine-image drops quality; aspect_ratio still sent."""
    mock_openai_client.images = MagicMock()
    mock_openai_client.images.generate = AsyncMock(
        return_value=SimpleNamespace(
            data=[_image_item(url="https://cdn.example/q.png")]
        )
    )

    with caplog.at_level("WARNING"):
        await hass.services.async_call(
            DOMAIN,
            SERVICE_GENERATE_IMAGE,
            {
                "config_entry": mock_config_entry.entry_id,
                CONF_PROMPT: "no quality",
                "quality": "medium",
                "aspect_ratio": "1:1",
            },
            blocking=True,
            return_response=True,
        )

    kwargs = mock_openai_client.images.generate.await_args.kwargs
    assert kwargs["model"] == RECOMMENDED_IMAGE_GENERATION_MODEL
    assert kwargs["extra_body"] == {"aspect_ratio": "1:1"}
    assert "quality" not in kwargs["extra_body"]
    assert "only supported for grok-imagine-image-2.0" in caplog.text


async def test_generate_image_quality_uses_options_image_model(
    hass: HomeAssistant,
    mock_openai_client: MagicMock,
) -> None:
    """options[image_model]=2.0 allows quality when call omits model."""
    entry = MockConfigEntry(
        domain=DOMAIN,
        title="xAI Grok",
        data={CONF_API_KEY: "test-key"},
        options={
            **dict(RECOMMENDED_OPTIONS),
            CONF_IMAGE_MODEL: "grok-imagine-image-2.0",
        },
        version=1,
        minor_version=3,
        subentries_data=[
            {
                "subentry_type": "ai_task_data",
                "title": "Grok AI Task",
                "data": dict(RECOMMENDED_AI_TASK_OPTIONS),
                "unique_id": None,
            }
        ],
    )
    entry.add_to_hass(hass)

    with (
        patch(
            "custom_components.grok_conversation.openai.AsyncOpenAI",
            return_value=mock_openai_client,
        ),
        patch(
            "custom_components.grok_conversation.async_validate_voice_access",
            return_value=(True, "ok"),
        ),
        patch(
            "custom_components.grok_conversation.get_async_client",
            return_value=None,
        ),
    ):
        assert await hass.config_entries.async_setup(entry.entry_id)
        await hass.async_block_till_done()
    entry.runtime_data = mock_openai_client

    mock_openai_client.images = MagicMock()
    mock_openai_client.images.generate = AsyncMock(
        return_value=SimpleNamespace(
            data=[_image_item(url="https://cdn.example/opt.png")]
        )
    )

    await hass.services.async_call(
        DOMAIN,
        SERVICE_GENERATE_IMAGE,
        {
            "config_entry": entry.entry_id,
            CONF_PROMPT: "from options model",
            "quality": "low",
        },
        blocking=True,
        return_response=True,
    )

    kwargs = mock_openai_client.images.generate.await_args.kwargs
    assert kwargs["model"] == "grok-imagine-image-2.0"
    assert kwargs["extra_body"] == {"quality": "low"}


async def test_generate_image_api_error(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_openai_client: MagicMock,
) -> None:
    """OpenAIError maps to HomeAssistantError."""
    mock_openai_client.images = MagicMock()
    mock_openai_client.images.generate = AsyncMock(
        side_effect=openai.OpenAIError("boom")
    )

    with pytest.raises(HomeAssistantError, match="Error generating image"):
        await hass.services.async_call(
            DOMAIN,
            SERVICE_GENERATE_IMAGE,
            {
                "config_entry": mock_config_entry.entry_id,
                CONF_PROMPT: "fail",
            },
            blocking=True,
            return_response=True,
        )


async def test_generate_image_without_reference_still_uses_generate(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_openai_client: MagicMock,
) -> None:
    """No reference_images → images.generate only; post(/images/edits) unused."""
    mock_openai_client.images = MagicMock()
    mock_openai_client.images.generate = AsyncMock(
        return_value=SimpleNamespace(
            data=[_image_item(url="https://cdn.example/plain.png")]
        )
    )
    mock_openai_client.post = AsyncMock()

    await hass.services.async_call(
        DOMAIN,
        SERVICE_GENERATE_IMAGE,
        {
            "config_entry": mock_config_entry.entry_id,
            CONF_PROMPT: "no edit",
        },
        blocking=True,
        return_response=True,
    )

    mock_openai_client.images.generate.assert_awaited_once()
    mock_openai_client.post.assert_not_called()


async def test_generate_image_reference_path_posts_edits_json(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_openai_client: MagicMock,
    tmp_path,
) -> None:
    """Local reference path → POST /images/edits with data URI image object."""
    allowed = tmp_path / "allowed"
    allowed.mkdir()
    hass.config.allowlist_external_dirs.add(str(allowed))
    img = allowed / "ref.png"
    img.write_bytes(_PNG)

    mock_openai_client.images = MagicMock()
    mock_openai_client.images.generate = AsyncMock()
    mock_openai_client.post = AsyncMock(
        return_value=SimpleNamespace(
            data=[_image_item(b64_json="c2tldGNo", mime_type="image/png")]
        )
    )

    response = await hass.services.async_call(
        DOMAIN,
        SERVICE_GENERATE_IMAGE,
        {
            "config_entry": mock_config_entry.entry_id,
            CONF_PROMPT: "pencil sketch",
            "model": "grok-imagine-image-2.0",
            "reference_images": [str(img)],
            "response_format": "b64_json",
        },
        blocking=True,
        return_response=True,
    )

    mock_openai_client.images.generate.assert_not_called()
    mock_openai_client.post.assert_awaited_once()
    path, kwargs = (
        mock_openai_client.post.await_args.args[0],
        mock_openai_client.post.await_args.kwargs,
    )
    assert path == "/images/edits"
    body = kwargs["body"]
    assert body["model"] == "grok-imagine-image-2.0"
    assert body["prompt"] == "pencil sketch"
    assert body["response_format"] == "b64_json"
    assert "image" in body
    assert body["image"]["type"] == "image_url"
    assert body["image"]["url"].startswith("data:image/png;base64,")
    assert "images" not in body
    assert response["images"][0]["b64_json"] == "c2tldGNo"


async def test_generate_image_reference_public_url(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_openai_client: MagicMock,
) -> None:
    """Public http(s) URL is forwarded as image.url without downloading."""
    mock_openai_client.post = AsyncMock(
        return_value=SimpleNamespace(
            data=[_image_item(url="https://cdn.example/edited.png")]
        )
    )

    await hass.services.async_call(
        DOMAIN,
        SERVICE_GENERATE_IMAGE,
        {
            "config_entry": mock_config_entry.entry_id,
            CONF_PROMPT: "make it rainy",
            "model": "grok-imagine-image-2.0",
            "reference_images": [
                "https://docs.x.ai/assets/api-examples/images/style-realistic.png"
            ],
        },
        blocking=True,
        return_response=True,
    )

    body = mock_openai_client.post.await_args.kwargs["body"]
    assert body["image"] == {
        "url": "https://docs.x.ai/assets/api-examples/images/style-realistic.png",
        "type": "image_url",
    }


async def test_generate_image_reference_rejects_unsupported_model(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_openai_client: MagicMock,
    tmp_path,
) -> None:
    """Default grok-imagine-image rejects refs before any file read."""
    allowed = tmp_path / "allowed"
    allowed.mkdir()
    hass.config.allowlist_external_dirs.add(str(allowed))
    img = allowed / "ref.png"
    img.write_bytes(_PNG)
    mock_openai_client.post = AsyncMock()
    mock_openai_client.images = MagicMock()
    mock_openai_client.images.generate = AsyncMock()

    with (
        patch(
            "custom_components.grok_conversation._read_path_bytes",
            side_effect=AssertionError("must not read"),
        ),
        pytest.raises(
            HomeAssistantError,
            match="grok-imagine-image-2.0",
        ),
    ):
        await hass.services.async_call(
            DOMAIN,
            SERVICE_GENERATE_IMAGE,
            {
                "config_entry": mock_config_entry.entry_id,
                CONF_PROMPT: "edit me",
                "reference_images": [str(img)],
            },
            blocking=True,
            return_response=True,
        )

    mock_openai_client.post.assert_not_called()
    mock_openai_client.images.generate.assert_not_called()


async def test_generate_image_reference_rejects_bad_mime(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_openai_client: MagicMock,
    tmp_path,
) -> None:
    """GIF reference is rejected by magic-byte sniffing."""
    allowed = tmp_path / "allowed"
    allowed.mkdir()
    hass.config.allowlist_external_dirs.add(str(allowed))
    img = allowed / "ref.gif"
    img.write_bytes(b"GIF89a")
    mock_openai_client.post = AsyncMock()

    with pytest.raises(HomeAssistantError, match="JPEG, PNG, or WebP"):
        await hass.services.async_call(
            DOMAIN,
            SERVICE_GENERATE_IMAGE,
            {
                "config_entry": mock_config_entry.entry_id,
                CONF_PROMPT: "edit me",
                "model": "grok-imagine-image-2.0",
                "reference_images": [str(img)],
            },
            blocking=True,
            return_response=True,
        )

    mock_openai_client.post.assert_not_called()


async def test_generate_image_allowlist_outside_raises_before_read(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_openai_client: MagicMock,
    tmp_path,
) -> None:
    """Path outside allowlist raises; file is never read."""
    allowed = tmp_path / "allowed"
    allowed.mkdir()
    hass.config.allowlist_external_dirs = {str(allowed)}
    outside = tmp_path / "secret.png"
    outside.write_bytes(_PNG)
    mock_openai_client.post = AsyncMock()

    with (
        patch(
            "custom_components.grok_conversation._read_path_bytes",
            side_effect=AssertionError("must not read"),
        ),
        pytest.raises(HomeAssistantError, match="not allowed"),
    ):
        await hass.services.async_call(
            DOMAIN,
            SERVICE_GENERATE_IMAGE,
            {
                "config_entry": mock_config_entry.entry_id,
                CONF_PROMPT: "edit",
                "model": "grok-imagine-image-2.0",
                "reference_images": [str(outside)],
            },
            blocking=True,
            return_response=True,
        )
    mock_openai_client.post.assert_not_called()


async def test_generate_image_allowlist_parent_traversal_raises_before_read(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_openai_client: MagicMock,
    tmp_path,
) -> None:
    """``allowed/../secret.png`` is rejected before read."""
    allowed = tmp_path / "allowed"
    allowed.mkdir()
    hass.config.allowlist_external_dirs = {str(allowed)}
    secret = tmp_path / "secret.png"
    secret.write_bytes(_PNG)
    traversal = str(allowed / ".." / "secret.png")
    mock_openai_client.post = AsyncMock()

    with (
        patch(
            "custom_components.grok_conversation._read_path_bytes",
            side_effect=AssertionError("must not read"),
        ),
        pytest.raises(HomeAssistantError, match="not allowed"),
    ):
        await hass.services.async_call(
            DOMAIN,
            SERVICE_GENERATE_IMAGE,
            {
                "config_entry": mock_config_entry.entry_id,
                CONF_PROMPT: "edit",
                "model": "grok-imagine-image-2.0",
                "reference_images": [traversal],
            },
            blocking=True,
            return_response=True,
        )
    mock_openai_client.post.assert_not_called()


async def test_generate_image_allowlist_symlink_outside_raises_before_read(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_openai_client: MagicMock,
    tmp_path,
) -> None:
    """Symlink inside allowlist pointing outside is rejected before read."""
    allowed = tmp_path / "allowed"
    allowed.mkdir()
    hass.config.allowlist_external_dirs = {str(allowed)}
    outside = tmp_path / "secret.png"
    outside.write_bytes(_PNG)
    link = allowed / "link.png"
    link.symlink_to(outside)
    mock_openai_client.post = AsyncMock()

    with (
        patch(
            "custom_components.grok_conversation._read_path_bytes",
            side_effect=AssertionError("must not read"),
        ),
        pytest.raises(HomeAssistantError, match="not allowed"),
    ):
        await hass.services.async_call(
            DOMAIN,
            SERVICE_GENERATE_IMAGE,
            {
                "config_entry": mock_config_entry.entry_id,
                CONF_PROMPT: "edit",
                "model": "grok-imagine-image-2.0",
                "reference_images": [str(link)],
            },
            blocking=True,
            return_response=True,
        )
    mock_openai_client.post.assert_not_called()


async def test_generate_image_allowlist_symlink_inside_uses_resolved_path(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_openai_client: MagicMock,
    tmp_path,
) -> None:
    """In-allowlist symlink → ``_stat_and_read_path`` gets the resolved target.

    Kills the Path(ref) mutants for the allowlist check (stat) and the read:
    both must use the resolved path, not the original symlink ``Path(ref)``.
    """
    allowed = tmp_path / "allowed"
    allowed.mkdir()
    hass.config.allowlist_external_dirs = {str(allowed)}
    target = allowed / "real.png"
    target.write_bytes(_PNG)
    link = allowed / "link.png"
    link.symlink_to(target.resolve())
    ref = str(link)
    resolved = Path(ref).expanduser().resolve()
    assert resolved == target.resolve()
    assert Path(ref) != resolved

    mock_openai_client.post = AsyncMock(
        return_value=SimpleNamespace(
            data=[_image_item(b64_json="b3V0", mime_type="image/png")]
        )
    )

    stat_read_paths: list[Path] = []
    allowlist_args: list[str] = []
    real_stat_and_read = _stat_and_read_path
    real_is_allowed = hass.config.is_allowed_path

    def _stat_spy(path: Path, max_bytes: int = IMAGE_EDIT_MAX_BYTES) -> bytes:
        stat_read_paths.append(path)
        return real_stat_and_read(path, max_bytes)

    def _allowlist_spy(path: str) -> bool:
        allowlist_args.append(path)
        return real_is_allowed(path)

    with (
        patch(
            "custom_components.grok_conversation._stat_and_read_path",
            side_effect=_stat_spy,
        ),
        patch.object(hass.config, "is_allowed_path", side_effect=_allowlist_spy),
    ):
        await hass.services.async_call(
            DOMAIN,
            SERVICE_GENERATE_IMAGE,
            {
                "config_entry": mock_config_entry.entry_id,
                CONF_PROMPT: "edit",
                "model": "grok-imagine-image-2.0",
                "reference_images": [ref],
            },
            blocking=True,
            return_response=True,
        )

    assert stat_read_paths == [resolved]
    assert allowlist_args == [str(resolved)]
    mock_openai_client.post.assert_awaited_once()


async def test_generate_image_six_refs_raises_before_read(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_openai_client: MagicMock,
    tmp_path,
) -> None:
    """More than 5 refs raises before any file read or API call."""
    allowed = tmp_path / "allowed"
    allowed.mkdir()
    hass.config.allowlist_external_dirs.add(str(allowed))
    paths = []
    for i in range(IMAGE_EDIT_MAX_IMAGES + 1):
        p = allowed / f"r{i}.png"
        p.write_bytes(_PNG)
        paths.append(str(p))
    mock_openai_client.post = AsyncMock()

    with (
        patch(
            "custom_components.grok_conversation._read_path_bytes",
            side_effect=AssertionError("must not read"),
        ),
        pytest.raises(HomeAssistantError, match=str(IMAGE_EDIT_MAX_IMAGES)),
    ):
        await hass.services.async_call(
            DOMAIN,
            SERVICE_GENERATE_IMAGE,
            {
                "config_entry": mock_config_entry.entry_id,
                CONF_PROMPT: "edit",
                "model": "grok-imagine-image-2.0",
                "reference_images": paths,
            },
            blocking=True,
            return_response=True,
        )
    mock_openai_client.post.assert_not_called()


async def test_generate_image_oversize_file_never_calls_read_bytes(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_openai_client: MagicMock,
    tmp_path,
    monkeypatch,
) -> None:
    """Oversize allowlisted file is rejected via stat; read_bytes never runs."""
    allowed = tmp_path / "allowed"
    allowed.mkdir()
    hass.config.allowlist_external_dirs.add(str(allowed))
    big = allowed / "big.png"
    with big.open("wb") as handle:
        handle.truncate(IMAGE_EDIT_MAX_BYTES + 1)

    read_calls: list = []

    def _spy(path):
        read_calls.append(path)
        return _PNG

    monkeypatch.setattr(
        "custom_components.grok_conversation._read_path_bytes", _spy
    )
    mock_openai_client.post = AsyncMock()

    with pytest.raises(HomeAssistantError, match="10 MB"):
        await hass.services.async_call(
            DOMAIN,
            SERVICE_GENERATE_IMAGE,
            {
                "config_entry": mock_config_entry.entry_id,
                CONF_PROMPT: "edit",
                "model": "grok-imagine-image-2.0",
                "reference_images": [str(big)],
            },
            blocking=True,
            return_response=True,
        )
    assert read_calls == []
    mock_openai_client.post.assert_not_called()


async def test_generate_image_total_cap_three_8mb_refs_never_calls_client(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_openai_client: MagicMock,
    tmp_path,
) -> None:
    """Three 8 MB refs exceed the 20 MB aggregate; xAI client is never called."""
    allowed = tmp_path / "allowed"
    allowed.mkdir()
    hass.config.allowlist_external_dirs.add(str(allowed))
    eight_mb = 8 * 1024 * 1024
    assert eight_mb < IMAGE_EDIT_MAX_BYTES
    assert 3 * eight_mb > IMAGE_EDIT_MAX_TOTAL_BYTES
    paths: list[str] = []
    for i in range(3):
        img = allowed / f"ref{i}.png"
        with img.open("wb") as handle:
            handle.write(_PNG)
            handle.truncate(eight_mb)
        paths.append(str(img))
    mock_openai_client.post = AsyncMock()
    mock_openai_client.images = MagicMock()
    mock_openai_client.images.generate = AsyncMock()

    with pytest.raises(HomeAssistantError, match="20 MB"):
        await hass.services.async_call(
            DOMAIN,
            SERVICE_GENERATE_IMAGE,
            {
                "config_entry": mock_config_entry.entry_id,
                CONF_PROMPT: "edit",
                "model": "grok-imagine-image-2.0",
                "reference_images": paths,
            },
            blocking=True,
            return_response=True,
        )

    mock_openai_client.post.assert_not_called()
    mock_openai_client.images.generate.assert_not_called()


async def test_generate_image_allowlist_uses_executor(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_openai_client: MagicMock,
    tmp_path,
) -> None:
    """``is_allowed_path`` must run via ``async_add_executor_job`` (blocking I/O)."""
    allowed = tmp_path / "allowed"
    allowed.mkdir()
    hass.config.allowlist_external_dirs.add(str(allowed))
    img = allowed / "ref.png"
    img.write_bytes(_PNG)
    mock_openai_client.post = AsyncMock(
        return_value=SimpleNamespace(
            data=[_image_item(b64_json="b3V0", mime_type="image/png")]
        )
    )

    original = hass.async_add_executor_job
    executor_targets: list = []

    async def _spy(target, *args, **kwargs):
        executor_targets.append(target)
        return await original(target, *args, **kwargs)

    with patch.object(hass, "async_add_executor_job", side_effect=_spy):
        await hass.services.async_call(
            DOMAIN,
            SERVICE_GENERATE_IMAGE,
            {
                "config_entry": mock_config_entry.entry_id,
                CONF_PROMPT: "edit",
                "model": "grok-imagine-image-2.0",
                "reference_images": [str(img)],
            },
            blocking=True,
            return_response=True,
        )

    assert hass.config.is_allowed_path in executor_targets


async def test_generate_image_media_source_local(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_openai_client: MagicMock,
    tmp_path,
) -> None:
    """Local media-source path is read and posted to /images/edits."""
    img = tmp_path / "media.png"
    img.write_bytes(_PNG)
    mock_openai_client.post = AsyncMock(
        return_value=SimpleNamespace(
            data=[_image_item(b64_json="bWVkaWE=", mime_type="image/png")]
        )
    )

    with patch(
        "homeassistant.components.media_source.async_resolve_media",
        return_value=MagicMock(
            url=None, mime_type="image/png", path=img
        ),
    ):
        response = await hass.services.async_call(
            DOMAIN,
            SERVICE_GENERATE_IMAGE,
            {
                "config_entry": mock_config_entry.entry_id,
                CONF_PROMPT: "edit",
                "model": "grok-imagine-image-2.0",
                "reference_images": ["media-source://media/media.png"],
                "response_format": "b64_json",
            },
            blocking=True,
            return_response=True,
        )

    body = mock_openai_client.post.await_args.kwargs["body"]
    assert body["image"]["url"].startswith("data:image/png;base64,")
    assert response["images"][0]["b64_json"] == "bWVkaWE="


async def test_generate_image_media_source_remote_no_path(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_openai_client: MagicMock,
) -> None:
    """Remote media-source (path None) raises without API call."""
    mock_openai_client.post = AsyncMock()
    with (
        patch(
            "homeassistant.components.media_source.async_resolve_media",
            return_value=MagicMock(
                url="https://cdn.example/remote.png",
                mime_type="image/png",
                path=None,
            ),
        ),
        pytest.raises(HomeAssistantError, match="Only local media-source"),
    ):
        await hass.services.async_call(
            DOMAIN,
            SERVICE_GENERATE_IMAGE,
            {
                "config_entry": mock_config_entry.entry_id,
                CONF_PROMPT: "edit",
                "model": "grok-imagine-image-2.0",
                "reference_images": ["media-source://media/remote.png"],
            },
            blocking=True,
            return_response=True,
        )
    mock_openai_client.post.assert_not_called()


async def test_generate_image_camera_admin_allowed(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_openai_client: MagicMock,
    hass_admin_user,
) -> None:
    """Admin can snapshot a camera entity as a reference image."""
    from homeassistant.core import Context

    hass.states.async_set("camera.driveway", "idle")
    mock_openai_client.post = AsyncMock(
        return_value=SimpleNamespace(
            data=[_image_item(b64_json="Y2Ft", mime_type="image/jpeg")]
        )
    )
    camera_image = MagicMock(content=_JPEG, content_type="image/jpeg")

    with patch(
        "homeassistant.components.camera.async_get_image",
        new_callable=AsyncMock,
        return_value=camera_image,
    ) as mock_cam:
        await hass.services.async_call(
            DOMAIN,
            SERVICE_GENERATE_IMAGE,
            {
                "config_entry": mock_config_entry.entry_id,
                CONF_PROMPT: "sketch",
                "model": "grok-imagine-image-2.0",
                "reference_images": ["camera.driveway"],
                "response_format": "b64_json",
            },
            blocking=True,
            return_response=True,
            context=Context(user_id=hass_admin_user.id),
        )

    mock_cam.assert_awaited_once()
    body = mock_openai_client.post.await_args.kwargs["body"]
    assert body["image"]["url"].startswith("data:image/jpeg;base64,")


async def test_generate_image_camera_non_admin_denied(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_openai_client: MagicMock,
    hass_read_only_user,
) -> None:
    """Non-admin without entity POLICY_READ cannot snapshot a camera."""
    from homeassistant.core import Context
    from homeassistant.exceptions import Unauthorized

    hass.states.async_set("camera.driveway", "idle")
    # Read-only group can typically read all entities in stock HA — force deny.
    hass_read_only_user.mock_policy({"entities": {"entity_ids": {}}})
    mock_openai_client.post = AsyncMock()

    with (
        patch(
            "homeassistant.components.camera.async_get_image",
            new_callable=AsyncMock,
            side_effect=AssertionError("must not snapshot"),
        ),
        pytest.raises(Unauthorized),
    ):
        await hass.services.async_call(
            DOMAIN,
            SERVICE_GENERATE_IMAGE,
            {
                "config_entry": mock_config_entry.entry_id,
                CONF_PROMPT: "sketch",
                "model": "grok-imagine-image-2.0",
                "reference_images": ["camera.driveway"],
            },
            blocking=True,
            return_response=True,
            context=Context(user_id=hass_read_only_user.id),
        )
    mock_openai_client.post.assert_not_called()


async def test_generate_image_camera_missing_entity(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_openai_client: MagicMock,
) -> None:
    """Missing camera entity raises a clear HomeAssistantError."""
    mock_openai_client.post = AsyncMock()
    with (
        patch(
            "homeassistant.components.camera.async_get_image",
            new_callable=AsyncMock,
            side_effect=AssertionError("must not snapshot"),
        ),
        pytest.raises(HomeAssistantError, match="not found"),
    ):
        await hass.services.async_call(
            DOMAIN,
            SERVICE_GENERATE_IMAGE,
            {
                "config_entry": mock_config_entry.entry_id,
                CONF_PROMPT: "sketch",
                "model": "grok-imagine-image-2.0",
                "reference_images": ["camera.does_not_exist"],
            },
            blocking=True,
            return_response=True,
        )
    mock_openai_client.post.assert_not_called()


async def test_photo_analysis_uses_vision_default(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_openai_client: MagicMock,
) -> None:
    """photo_analysis prefers the chat model when it supports images."""
    with patch(
        "custom_components.grok_conversation.async_chat_completion",
        new_callable=AsyncMock,
    ) as mock_chat:
        mock_chat.return_value = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="a plant"))],
            usage=SimpleNamespace(prompt_tokens=1, completion_tokens=2),
        )
        response = await hass.services.async_call(
            DOMAIN,
            SERVICE_PHOTO_ANALYSIS,
            {
                "config_entry": mock_config_entry.entry_id,
                "prompt": "What is this?",
                "images": ["https://example.com/plant.jpg"],
            },
            blocking=True,
            return_response=True,
        )

    assert mock_chat.await_args.kwargs["model"] == RECOMMENDED_CHAT_MODEL
    assert response["model"] == RECOMMENDED_CHAT_MODEL


async def test_photo_analysis_uses_option_and_remaps_retired(
    hass: HomeAssistant,
    mock_openai_client: MagicMock,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Vision option used when chat is text-only; retired per-call override remaps."""
    entry = MockConfigEntry(
        domain=DOMAIN,
        title="xAI Grok",
        data={CONF_API_KEY: "test-key"},
        options={
            **dict(RECOMMENDED_OPTIONS),
            CONF_CHAT_MODEL: "text-only-custom",
            CONF_VISION_MODEL: "grok-4.6",
        },
        version=1,
        minor_version=3,
        subentries_data=[
            {
                "subentry_type": "ai_task_data",
                "title": "Grok AI Task",
                "data": dict(RECOMMENDED_AI_TASK_OPTIONS),
                "unique_id": None,
            }
        ],
    )
    entry.add_to_hass(hass)

    with (
        patch(
            "custom_components.grok_conversation.openai.AsyncOpenAI",
            return_value=mock_openai_client,
        ),
        patch(
            "custom_components.grok_conversation.async_validate_voice_access",
            return_value=(True, "ok"),
        ),
        patch(
            "custom_components.grok_conversation.get_async_client",
            return_value=None,
        ),
    ):
        assert await hass.config_entries.async_setup(entry.entry_id)
        await hass.async_block_till_done()
    entry.runtime_data = mock_openai_client

    with patch(
        "custom_components.grok_conversation.async_chat_completion",
        new_callable=AsyncMock,
    ) as mock_chat:
        mock_chat.return_value = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="ok"))],
            usage=SimpleNamespace(prompt_tokens=1, completion_tokens=1),
        )
        resp = await hass.services.async_call(
            DOMAIN,
            SERVICE_PHOTO_ANALYSIS,
            {
                "config_entry": entry.entry_id,
                "prompt": "Describe",
                "images": ["https://example.com/a.jpg"],
            },
            blocking=True,
            return_response=True,
        )
        assert resp["model"] == "grok-4.6"

        with caplog.at_level("WARNING"):
            resp2 = await hass.services.async_call(
                DOMAIN,
                SERVICE_QUERY_IMAGE,
                {
                    "config_entry": entry.entry_id,
                    "prompt": "Describe",
                    "images": [{"url": "https://example.com/a.jpg"}],
                    "model": "grok-2-vision-1212",
                },
                blocking=True,
                return_response=True,
            )
        assert resp2["model"] == RECOMMENDED_VISION_MODEL
        assert "retired" in caplog.text


async def test_generate_content_with_image_uses_vision(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_openai_client: MagicMock,
    tmp_path,
) -> None:
    """generate_content with an image file prefers the chat model when capable."""
    img = tmp_path / "snap.jpg"
    img.write_bytes(b"\xff\xd8\xff\xd9")

    with (
        patch(
            "custom_components.grok_conversation.async_chat_completion",
            new_callable=AsyncMock,
        ) as mock_chat,
        patch.object(hass.config, "is_allowed_path", return_value=True),
        patch(
            "custom_components.grok_conversation.encode_file",
            return_value=("image/jpeg", "qq"),
        ),
    ):
        mock_chat.return_value = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="seen"))],
            usage=SimpleNamespace(prompt_tokens=1, completion_tokens=1),
        )
        resp = await hass.services.async_call(
            DOMAIN,
            SERVICE_GENERATE_CONTENT,
            {
                "config_entry": mock_config_entry.entry_id,
                CONF_PROMPT: "What is in this image?",
                "filenames": [str(img)],
            },
            blocking=True,
            return_response=True,
        )

    assert mock_chat.await_args.kwargs["model"] == RECOMMENDED_CHAT_MODEL
    assert resp["model"] == RECOMMENDED_CHAT_MODEL


async def test_migrate_entry_rewrites_retired_vision_and_fast(
    hass: HomeAssistant,
    mock_openai_client: MagicMock,
) -> None:
    """Migration to minor 3 rewrites retired vision + fast/fallback on entry + subentry."""
    assert await async_setup_component(hass, "homeassistant", {})
    entry = MockConfigEntry(
        domain=DOMAIN,
        title="xAI Grok",
        data={CONF_API_KEY: "test-key"},
        options={
            CONF_CHAT_MODEL: RECOMMENDED_CHAT_MODEL,
            CONF_VISION_MODEL: "grok-2-vision-1212",
            CONF_FAST_MODEL: "grok-4-1-fast-non-reasoning",
            CONF_FALLBACK_MODEL: "grok-3-mini-fast",
            "live_search": "web",
        },
        version=1,
        minor_version=1,
        subentries_data=[
            {
                "subentry_type": "ai_task_data",
                "title": "Grok AI Task",
                "data": {
                    **dict(RECOMMENDED_AI_TASK_OPTIONS),
                    CONF_CHAT_MODEL: "grok-4-1-fast-non-reasoning",
                },
                "unique_id": None,
            },
            {
                "subentry_type": "conversation",
                "title": "Grok Assist",
                "data": {
                    CONF_CHAT_MODEL: "grok-3",
                    CONF_FAST_MODEL: "grok-4-fast-non-reasoning",
                    CONF_FALLBACK_MODEL: "grok-3-mini",
                },
                "unique_id": None,
            },
        ],
    )
    entry.add_to_hass(hass)

    with (
        patch(
            "custom_components.grok_conversation.openai.AsyncOpenAI",
            return_value=mock_openai_client,
        ),
        patch(
            "custom_components.grok_conversation.async_validate_voice_access",
            return_value=(True, "ok"),
        ),
        patch(
            "custom_components.grok_conversation.get_async_client",
            return_value=None,
        ),
    ):
        assert await hass.config_entries.async_setup(entry.entry_id)
        await hass.async_block_till_done()

    assert entry.minor_version == 4
    assert CONF_VISION_MODEL not in entry.options
    assert CONF_CHAT_MODEL not in entry.options

    ai_task = next(
        s for s in entry.subentries.values() if s.subentry_type == "ai_task_data"
    )
    assert ai_task.data[CONF_CHAT_MODEL] == RECOMMENDED_CHAT_MODEL

    conversation = next(
        s for s in entry.subentries.values() if s.subentry_type == "conversation"
    )
    assert conversation.data[CONF_CHAT_MODEL] == RECOMMENDED_CHAT_MODEL
    assert conversation.data[CONF_FAST_MODEL] == RECOMMENDED_FAST_MODEL
    assert conversation.data[CONF_FALLBACK_MODEL] == RECOMMENDED_FALLBACK_MODEL
    assert conversation.data[CONF_VISION_MODEL] == RECOMMENDED_VISION_MODEL
    assert conversation.data.get("live_search") == "web"


async def test_migrate_entry_without_vision_model(
    hass: HomeAssistant,
    mock_openai_client: MagicMock,
) -> None:
    """v1.1 entry without vision_model migrates cleanly to minor 4."""
    assert await async_setup_component(hass, "homeassistant", {})
    entry = MockConfigEntry(
        domain=DOMAIN,
        title="xAI Grok",
        data={CONF_API_KEY: "test-key"},
        options={CONF_CHAT_MODEL: RECOMMENDED_CHAT_MODEL},
        version=1,
        minor_version=1,
    )
    entry.add_to_hass(hass)

    with (
        patch(
            "custom_components.grok_conversation.openai.AsyncOpenAI",
            return_value=mock_openai_client,
        ),
        patch(
            "custom_components.grok_conversation.async_validate_voice_access",
            return_value=(True, "ok"),
        ),
        patch(
            "custom_components.grok_conversation.get_async_client",
            return_value=None,
        ),
    ):
        assert await hass.config_entries.async_setup(entry.entry_id)
        await hass.async_block_till_done()

    assert entry.minor_version == 4
    conversation = next(
        s for s in entry.subentries.values() if s.subentry_type == "conversation"
    )
    assert conversation.data.get(CONF_VISION_MODEL) not in RETIRED_VISION_MODELS
    assert conversation.data[CONF_CHAT_MODEL] == RECOMMENDED_CHAT_MODEL


async def test_options_flow_rejects_retired_fast_and_vision(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_openai_client: MagicMock,
) -> None:
    """Conversation subentry flow rejects retired fast/vision ids and saves current ones."""
    from tests.conftest import conversation_subentry

    conv = conversation_subentry(mock_config_entry)
    with (
        patch(
            "custom_components.grok_conversation.config_flow.async_list_chat_models",
            return_value=[RECOMMENDED_CHAT_MODEL, RECOMMENDED_VISION_MODEL, "grok-4.6"],
        ),
        patch(
            "custom_components.grok_conversation.config_flow.openai.AsyncOpenAI",
            return_value=mock_openai_client,
        ),
        patch(
            "custom_components.grok_conversation.config_flow.get_async_client",
            return_value=None,
        ),
    ):
        result = await hass.config_entries.subentries.async_init(
            (mock_config_entry.entry_id, "conversation"),
            context={"source": "reconfigure", "subentry_id": conv.subentry_id},
        )
        assert result["type"] == FlowResultType.FORM

        # Reject retired vision
        result = await hass.config_entries.subentries.async_configure(
            result["flow_id"],
            {
                CONF_RECOMMENDED: True,
                CONF_CHAT_MODEL: RECOMMENDED_CHAT_MODEL,
                CONF_VISION_MODEL: "grok-2-vision-1212",
            },
        )
        assert result["type"] == FlowResultType.FORM
        assert result["errors"][CONF_VISION_MODEL] == "model_retired"

        # Reject retired fast
        result = await hass.config_entries.subentries.async_init(
            (mock_config_entry.entry_id, "conversation"),
            context={"source": "reconfigure", "subentry_id": conv.subentry_id},
        )
        result = await hass.config_entries.subentries.async_configure(
            result["flow_id"],
            {
                CONF_RECOMMENDED: True,
                CONF_CHAT_MODEL: RECOMMENDED_CHAT_MODEL,
                CONF_FAST_MODEL: "grok-4-1-fast-non-reasoning",
            },
        )
        assert result["type"] == FlowResultType.FORM
        assert result["errors"][CONF_FAST_MODEL] == "model_retired"

        # Save valid
        result = await hass.config_entries.subentries.async_init(
            (mock_config_entry.entry_id, "conversation"),
            context={"source": "reconfigure", "subentry_id": conv.subentry_id},
        )
        result = await hass.config_entries.subentries.async_configure(
            result["flow_id"],
            {
                CONF_RECOMMENDED: True,
                CONF_CHAT_MODEL: RECOMMENDED_CHAT_MODEL,
                CONF_VISION_MODEL: "grok-4.6",
                CONF_FAST_MODEL: RECOMMENDED_FAST_MODEL,
                CONF_FALLBACK_MODEL: RECOMMENDED_FALLBACK_MODEL,
            },
        )
        assert result["type"] in (FlowResultType.ABORT, FlowResultType.CREATE_ENTRY)
        updated = mock_config_entry.subentries[conv.subentry_id]
        assert updated.data[CONF_VISION_MODEL] == "grok-4.6"
        assert updated.data[CONF_FAST_MODEL] == RECOMMENDED_FAST_MODEL
        assert updated.data[CONF_FALLBACK_MODEL] == RECOMMENDED_FALLBACK_MODEL


@contextmanager
def _setup_patches(mock_openai_client: MagicMock):
    """Common patches for config entry setup during migration tests."""
    with ExitStack() as stack:
        stack.enter_context(
            patch(
                "custom_components.grok_conversation.openai.AsyncOpenAI",
                return_value=mock_openai_client,
            )
        )
        stack.enter_context(
            patch(
                "custom_components.grok_conversation.async_validate_voice_access",
                return_value=(True, "ok"),
            )
        )
        stack.enter_context(
            patch(
                "custom_components.grok_conversation.get_async_client",
                return_value=None,
            )
        )
        yield


async def test_migrate_minor_2_to_3_preserves_ai_task_subentry(
    hass: HomeAssistant,
    mock_openai_client: MagicMock,
) -> None:
    """1.9.0 path: minor 2 → 3 rewrites models without duplicating AI Task."""
    assert await async_setup_component(hass, "homeassistant", {})
    entry = MockConfigEntry(
        domain=DOMAIN,
        title="xAI Grok",
        data={CONF_API_KEY: "test-key"},
        options={
            CONF_CHAT_MODEL: RECOMMENDED_CHAT_MODEL,
            CONF_VISION_MODEL: "grok-2-vision-1212",
            CONF_FAST_MODEL: "grok-4-1-fast-non-reasoning",
            CONF_FALLBACK_MODEL: "grok-3-mini-fast",
            "live_search": "web",
            "keep_me": True,
        },
        version=1,
        minor_version=2,
        subentries_data=[
            {
                "subentry_type": "ai_task_data",
                "title": "Grok AI Task",
                "data": {
                    **dict(RECOMMENDED_AI_TASK_OPTIONS),
                    CONF_CHAT_MODEL: "grok-4-1-fast-non-reasoning",
                },
                "unique_id": None,
            }
        ],
    )
    entry.add_to_hass(hass)

    ai_before = next(
        s for s in entry.subentries.values() if s.subentry_type == "ai_task_data"
    )
    subentry_id_before = ai_before.subentry_id

    registry = er.async_get(hass)
    registry.async_get_or_create(
        "ai_task",
        DOMAIN,
        subentry_id_before,
        config_entry=entry,
        config_subentry_id=subentry_id_before,
        suggested_object_id="grok_ai_task",
    )
    entity_id_before = registry.async_get_entity_id(
        "ai_task", DOMAIN, subentry_id_before
    )

    with _setup_patches(mock_openai_client):
        assert await hass.config_entries.async_setup(entry.entry_id)
        await hass.async_block_till_done()

    assert entry.minor_version == 4
    ai_tasks = [
        s for s in entry.subentries.values() if s.subentry_type == "ai_task_data"
    ]
    assert len(ai_tasks) == 1
    assert ai_tasks[0].subentry_id == subentry_id_before
    assert ai_tasks[0].data[CONF_CHAT_MODEL] == RECOMMENDED_CHAT_MODEL
    conversation = next(
        s for s in entry.subentries.values() if s.subentry_type == "conversation"
    )
    assert conversation.data[CONF_VISION_MODEL] == RECOMMENDED_VISION_MODEL
    assert conversation.data[CONF_FAST_MODEL] == RECOMMENDED_FAST_MODEL
    assert conversation.data[CONF_FALLBACK_MODEL] == RECOMMENDED_FALLBACK_MODEL
    assert conversation.data.get("live_search") == "web"
    assert entry.options["keep_me"] is True
    assert (
        registry.async_get_entity_id("ai_task", DOMAIN, subentry_id_before)
        == entity_id_before
    )


async def test_migrate_minor_2_deleted_ai_task_stays_deleted(
    hass: HomeAssistant,
    mock_openai_client: MagicMock,
) -> None:
    """A minor-2 entry with no AI Task subentry must not get one re-added."""
    assert await async_setup_component(hass, "homeassistant", {})
    entry = MockConfigEntry(
        domain=DOMAIN,
        title="xAI Grok",
        data={CONF_API_KEY: "test-key"},
        options={
            CONF_CHAT_MODEL: RECOMMENDED_CHAT_MODEL,
            CONF_FAST_MODEL: "grok-4-1-fast-non-reasoning",
        },
        version=1,
        minor_version=2,
        # Intentionally empty: user deleted the AI Task subentry on 1.9.0
    )
    entry.add_to_hass(hass)
    assert not any(s.subentry_type == "ai_task_data" for s in entry.subentries.values())

    with _setup_patches(mock_openai_client):
        assert await hass.config_entries.async_setup(entry.entry_id)
        await hass.async_block_till_done()

    assert entry.minor_version == 4
    assert not any(s.subentry_type == "ai_task_data" for s in entry.subentries.values())
    conversation = next(
        s for s in entry.subentries.values() if s.subentry_type == "conversation"
    )
    assert conversation.data[CONF_FAST_MODEL] == RECOMMENDED_FAST_MODEL


async def test_migrate_multiple_ai_task_subentries(
    hass: HomeAssistant,
    mock_openai_client: MagicMock,
) -> None:
    """Each ai_task_data subentry with a retired chat_model is rewritten."""
    assert await async_setup_component(hass, "homeassistant", {})
    entry = MockConfigEntry(
        domain=DOMAIN,
        title="xAI Grok",
        data={CONF_API_KEY: "test-key"},
        options=dict(RECOMMENDED_OPTIONS),
        version=1,
        minor_version=2,
        subentries_data=[
            {
                "subentry_type": "ai_task_data",
                "title": "Task A",
                "data": {
                    **dict(RECOMMENDED_AI_TASK_OPTIONS),
                    CONF_CHAT_MODEL: "grok-4-1-fast-non-reasoning",
                },
                "unique_id": None,
            },
            {
                "subentry_type": "ai_task_data",
                "title": "Task B",
                "data": {
                    **dict(RECOMMENDED_AI_TASK_OPTIONS),
                    CONF_CHAT_MODEL: "grok-3-mini-fast",
                },
                "unique_id": None,
            },
        ],
    )
    entry.add_to_hass(hass)
    ids_before = {
        s.subentry_id
        for s in entry.subentries.values()
        if s.subentry_type == "ai_task_data"
    }

    with _setup_patches(mock_openai_client):
        assert await hass.config_entries.async_setup(entry.entry_id)
        await hass.async_block_till_done()

    assert entry.minor_version == 4
    ai_tasks = [
        s for s in entry.subentries.values() if s.subentry_type == "ai_task_data"
    ]
    assert len(ai_tasks) == 2
    assert {s.subentry_id for s in ai_tasks} == ids_before
    assert all(s.data[CONF_CHAT_MODEL] == RECOMMENDED_CHAT_MODEL for s in ai_tasks)


async def test_migrate_entry_idempotent(
    hass: HomeAssistant,
    mock_openai_client: MagicMock,
) -> None:
    """An entry already at minor 4 is left alone; re-running changes nothing."""
    assert await async_setup_component(hass, "homeassistant", {})
    from custom_components.grok_conversation.config_flow import (
        RECOMMENDED_CONVERSATION_OPTIONS,
        RECOMMENDED_PARENT_OPTIONS,
    )

    entry = MockConfigEntry(
        domain=DOMAIN,
        title="xAI Grok",
        data={CONF_API_KEY: "test-key"},
        options={**dict(RECOMMENDED_PARENT_OPTIONS), "keep_me": "stable"},
        version=1,
        minor_version=4,
        subentries_data=[
            {
                "subentry_type": "conversation",
                "title": "Grok Conversation",
                "data": dict(RECOMMENDED_CONVERSATION_OPTIONS),
                "unique_id": None,
            },
            {
                "subentry_type": "ai_task_data",
                "title": "Grok AI Task",
                "data": dict(RECOMMENDED_AI_TASK_OPTIONS),
                "unique_id": None,
            },
        ],
    )
    entry.add_to_hass(hass)
    options_before = dict(entry.options)
    sub_before = {sid: dict(s.data) for sid, s in entry.subentries.items()}

    with _setup_patches(mock_openai_client):
        assert await hass.config_entries.async_setup(entry.entry_id)
        await hass.async_block_till_done()

    assert entry.minor_version == 4
    assert dict(entry.options) == options_before
    assert {sid: dict(s.data) for sid, s in entry.subentries.items()} == sub_before

    assert await async_migrate_entry(hass, entry)
    assert entry.minor_version == 4
    assert dict(entry.options) == options_before
    assert {sid: dict(s.data) for sid, s in entry.subentries.items()} == sub_before


async def test_migrate_rejects_major_version_2(
    hass: HomeAssistant,
    mock_openai_client: MagicMock,
) -> None:
    """Downgrade guard: major version 2 fails setup with MIGRATION_ERROR."""
    assert await async_setup_component(hass, "homeassistant", {})
    entry = MockConfigEntry(
        domain=DOMAIN,
        title="xAI Grok",
        data={CONF_API_KEY: "test-key"},
        options=dict(RECOMMENDED_OPTIONS),
        version=2,
        minor_version=0,
    )
    entry.add_to_hass(hass)

    with _setup_patches(mock_openai_client):
        assert not await hass.config_entries.async_setup(entry.entry_id)
        await hass.async_block_till_done()

    assert entry.state is ConfigEntryState.MIGRATION_ERROR


@pytest.mark.parametrize("retired_id", sorted(RETIRED_VISION_MODELS))
async def test_migrate_each_retired_vision_id(
    hass: HomeAssistant,
    mock_openai_client: MagicMock,
    retired_id: str,
) -> None:
    """Every retired vision model id is rewritten; unrelated options survive."""
    assert await async_setup_component(hass, "homeassistant", {})
    entry = MockConfigEntry(
        domain=DOMAIN,
        title="xAI Grok",
        data={CONF_API_KEY: "test-key"},
        options={
            CONF_CHAT_MODEL: RECOMMENDED_CHAT_MODEL,
            CONF_VISION_MODEL: retired_id,
            "keep_me": retired_id,
        },
        version=1,
        minor_version=2,
        subentries_data=[
            {
                "subentry_type": "ai_task_data",
                "title": "Grok AI Task",
                "data": dict(RECOMMENDED_AI_TASK_OPTIONS),
                "unique_id": None,
            }
        ],
    )
    entry.add_to_hass(hass)

    with _setup_patches(mock_openai_client):
        assert await hass.config_entries.async_setup(entry.entry_id)
        await hass.async_block_till_done()

    assert entry.minor_version == 4
    conversation = next(
        s for s in entry.subentries.values() if s.subentry_type == "conversation"
    )
    assert conversation.data[CONF_VISION_MODEL] == RECOMMENDED_VISION_MODEL
    assert conversation.data[CONF_CHAT_MODEL] == RECOMMENDED_CHAT_MODEL
    assert entry.options["keep_me"] == retired_id


@pytest.mark.parametrize("retired_id", sorted(RETIRED_CHAT_MODELS))
@pytest.mark.parametrize(
    ("option_key", "recommended"),
    [
        (CONF_CHAT_MODEL, RECOMMENDED_CHAT_MODEL),
        (CONF_FAST_MODEL, RECOMMENDED_FAST_MODEL),
        (CONF_FALLBACK_MODEL, RECOMMENDED_FALLBACK_MODEL),
    ],
)
async def test_migrate_each_retired_chat_id(
    hass: HomeAssistant,
    mock_openai_client: MagicMock,
    retired_id: str,
    option_key: str,
    recommended: str,
) -> None:
    """Every retired chat/fast/fallback id is rewritten on the conversation subentry."""
    assert await async_setup_component(hass, "homeassistant", {})
    options = {
        CONF_CHAT_MODEL: RECOMMENDED_CHAT_MODEL,
        CONF_FAST_MODEL: RECOMMENDED_FAST_MODEL,
        CONF_FALLBACK_MODEL: RECOMMENDED_FALLBACK_MODEL,
        "keep_me": True,
    }
    options[option_key] = retired_id
    entry = MockConfigEntry(
        domain=DOMAIN,
        title="xAI Grok",
        data={CONF_API_KEY: "test-key"},
        options=options,
        version=1,
        minor_version=2,
        subentries_data=[
            {
                "subentry_type": "ai_task_data",
                "title": "Grok AI Task",
                "data": dict(RECOMMENDED_AI_TASK_OPTIONS),
                "unique_id": None,
            }
        ],
    )
    entry.add_to_hass(hass)

    with _setup_patches(mock_openai_client):
        assert await hass.config_entries.async_setup(entry.entry_id)
        await hass.async_block_till_done()

    assert entry.minor_version == 4
    conversation = next(
        s for s in entry.subentries.values() if s.subentry_type == "conversation"
    )
    assert conversation.data[option_key] == recommended
    assert entry.options["keep_me"] is True
    for key, value in (
        (CONF_CHAT_MODEL, RECOMMENDED_CHAT_MODEL),
        (CONF_FAST_MODEL, RECOMMENDED_FAST_MODEL),
        (CONF_FALLBACK_MODEL, RECOMMENDED_FALLBACK_MODEL),
    ):
        if key == option_key:
            continue
        assert conversation.data[key] == value


@pytest.mark.parametrize("retired_id", sorted(RETIRED_CHAT_MODELS))
async def test_migrate_each_retired_chat_id_on_ai_task_subentry(
    hass: HomeAssistant,
    mock_openai_client: MagicMock,
    retired_id: str,
) -> None:
    """Every retired chat model id is rewritten on ai_task_data subentries."""
    assert await async_setup_component(hass, "homeassistant", {})
    entry = MockConfigEntry(
        domain=DOMAIN,
        title="xAI Grok",
        data={CONF_API_KEY: "test-key"},
        options=dict(RECOMMENDED_OPTIONS),
        version=1,
        minor_version=2,
        subentries_data=[
            {
                "subentry_type": "ai_task_data",
                "title": "Grok AI Task",
                "data": {
                    **dict(RECOMMENDED_AI_TASK_OPTIONS),
                    CONF_CHAT_MODEL: retired_id,
                    "keep_me": "sub",
                },
                "unique_id": None,
            }
        ],
    )
    entry.add_to_hass(hass)

    with _setup_patches(mock_openai_client):
        assert await hass.config_entries.async_setup(entry.entry_id)
        await hass.async_block_till_done()

    assert entry.minor_version == 4
    ai_task = next(
        s for s in entry.subentries.values() if s.subentry_type == "ai_task_data"
    )
    assert ai_task.data[CONF_CHAT_MODEL] == RECOMMENDED_CHAT_MODEL
    assert ai_task.data["keep_me"] == "sub"
