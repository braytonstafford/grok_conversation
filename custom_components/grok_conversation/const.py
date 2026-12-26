"""Constants for the Grok Conversation integration."""

import logging

DOMAIN = "grok_conversation"
LOGGER = logging.getLogger(__package__)

# ---------------------------------------------------------------------------
# Config keys
# ---------------------------------------------------------------------------
CONF_CHAT_MODEL = "chat_model"
CONF_FAST_MODEL = "fast_model"
CONF_FALLBACK_MODEL = "fallback_model"
CONF_VISION_MODEL = "vision_model"
CONF_IMAGE_MODEL = "image_model"
CONF_FILENAMES = "filenames"
CONF_MAX_TOKENS = "max_tokens"
CONF_PAYLOAD_TEMPLATE = "payload_template"
CONF_PROMPT = "prompt"
CONF_REASONING_EFFORT = "reasoning_effort"
CONF_RECOMMENDED = "recommended"
CONF_TEMPERATURE = "temperature"
CONF_TOP_P = "top_p"

# Feature options
CONF_LIVE_SEARCH = "live_search"
# How Live Search combines with HA tools:
# - presearch: Responses search pass, then Chat Completions tool loop (legacy #26)
# - inline: web_search / x_search alongside HA function tools in one Responses loop
CONF_LIVE_SEARCH_STRATEGY = "live_search_strategy"
# Opt-in xAI Responses server tool ``code_interpreter`` (docs.grok.com Tools).
CONF_CODE_INTERPRETER = "code_interpreter"
# Opt-in Responses previous_response_id memory (store=true; 30-day xAI retention).
CONF_RESPONSE_MEMORY = "response_memory"
# Opt-in custom YAML tools (multiline YAML on the conversation subentry).
CONF_CUSTOM_TOOLS = "custom_tools"
CONF_SHOW_CITATIONS = "show_citations"
CONF_SEND_USER_NAME = "send_user_name"
CONF_LOCATION_CONTEXT = "location_context"
CONF_INTERACTION_MODE = "interaction_mode"
CONF_VOICE_OPTIMIZED = "voice_optimized"
CONF_AUTO_MODEL_ROUTING = "auto_model_routing"
CONF_HOME_CONTEXT = "home_context"
CONF_BUDGET_WARN_USD = "budget_warn_usd"
# Optional Live Search filters (empty = unrestricted; safe defaults)
CONF_SEARCH_ALLOWED_DOMAINS = "search_allowed_domains"
CONF_SEARCH_EXCLUDED_DOMAINS = "search_excluded_domains"
CONF_SEARCH_ALLOWED_X_HANDLES = "search_allowed_x_handles"
CONF_SEARCH_EXCLUDED_X_HANDLES = "search_excluded_x_handles"
CONF_SEARCH_FROM_DATE = "search_from_date"
CONF_SEARCH_TO_DATE = "search_to_date"

EVENT_AUTOMATION_REGISTERED = "automation_registered"
EVENT_USAGE_UPDATED = f"{DOMAIN}_usage_updated"

SERVICE_QUERY_IMAGE = "query_image"
SERVICE_ASK = "ask"
SERVICE_PHOTO_ANALYSIS = "photo_analysis"
SERVICE_CLEAR_MEMORY = "clear_memory"
SERVICE_RESET_STATS = "reset_stats"
SERVICE_HOME_BRIEFING = "home_briefing"
SERVICE_GENERATE_IMAGE = "generate_image"
SERVICE_GENERATE_CONTENT = "generate_content"

# ---------------------------------------------------------------------------
# Defaults / recommended
# ---------------------------------------------------------------------------
RECOMMENDED_CHAT_MODEL = "grok-4.3-latest"
# After the May 15 2026 retirement, xAI no longer lists a separate fast
# non-reasoning chat model cheaper/faster than grok-4.3
# (https://docs.x.ai/developers/models, https://docs.x.ai/developers/migration/may-15-retirement).
RECOMMENDED_FAST_MODEL = "grok-4.3"
RECOMMENDED_FALLBACK_MODEL = "grok-4.3"
# Cheapest documented image-capable chat model (text+image → text).
# See https://docs.x.ai/developers/models/grok-4.3
RECOMMENDED_VISION_MODEL = "grok-4.3"
RECOMMENDED_IMAGE_GENERATION_MODEL = "grok-imagine-image"
# Keep legacy alias used elsewhere
RECOMMENDED_IMAGE_MODEL = RECOMMENDED_IMAGE_GENERATION_MODEL

# Retired dedicated vision model ids (no longer listed by xAI).
RETIRED_VISION_MODELS = frozenset(
    {
        "grok-2-vision-1212",
        "grok-2-vision",
        "grok-2-vision-latest",
        "grok-vision-beta",
    }
)

# Retired chat / fast / fallback model ids (May 15 2026 + unlisted predecessors).
# https://docs.x.ai/developers/migration/may-15-retirement
RETIRED_CHAT_MODELS = frozenset(
    {
        "grok-4-1-fast-reasoning",
        "grok-4-1-fast-non-reasoning",
        "grok-4-fast-reasoning",
        "grok-4-fast-non-reasoning",
        "grok-4-0709",
        "grok-code-fast-1",
        "grok-3",
        "grok-3-mini",
        "grok-3-mini-fast",
        "grok-3-fast",
        "grok-2-latest",
        "grok-2",
        "grok-2-1212",
    }
)

# Models that should never appear as defaults / picker suggestions.
RETIRED_MODELS = RETIRED_VISION_MODELS | RETIRED_CHAT_MODELS

_RETIRED_CHAT_WARNED: set[str] = set()


def remap_retired_chat_model(model: str | None, replacement: str) -> str:
    """Return ``model``, or ``replacement`` when the id is retired.

    Logs one WARNING per retired id per process so stored options and
    automations keep working after the May 15 2026 retirement.
    """
    if not model:
        return replacement
    if model not in RETIRED_CHAT_MODELS:
        return model
    if model not in _RETIRED_CHAT_WARNED:
        _RETIRED_CHAT_WARNED.add(model)
        LOGGER.warning(
            "Chat model '%s' is retired; using '%s' instead. "
            "Update your integration options "
            "(https://docs.x.ai/developers/migration/may-15-retirement).",
            model,
            replacement,
        )
    return replacement


def effective_model_choice(
    current: str | None,
    recommended: str,
    *,
    retired: frozenset[str] | None = None,
) -> str:
    """Pick a non-retired model for options defaults / pickers."""
    retired_ids = retired if retired is not None else RETIRED_MODELS
    if current and current not in retired_ids:
        return current
    return recommended

# AI Task subentry defaults (image_model used by ai_task.generate_image)
DEFAULT_AI_TASK_NAME = "Grok AI Task"
DEFAULT_CONVERSATION_NAME = "Grok Conversation"
# Structured / longer AI Task replies need more headroom than Assist (600).
RECOMMENDED_AI_TASK_MAX_TOKENS = 2500
RECOMMENDED_AI_TASK_OPTIONS = {
    CONF_RECOMMENDED: True,
    CONF_CHAT_MODEL: RECOMMENDED_CHAT_MODEL,
    CONF_IMAGE_MODEL: RECOMMENDED_IMAGE_GENERATION_MODEL,
    CONF_MAX_TOKENS: RECOMMENDED_AI_TASK_MAX_TOKENS,
}

# Assist / conversation subentry option keys (not TTS/STT/budget on the parent).
CONVERSATION_OPTION_KEYS = frozenset(
    {
        CONF_RECOMMENDED,
        CONF_PROMPT,
        CONF_CHAT_MODEL,
        CONF_FAST_MODEL,
        CONF_FALLBACK_MODEL,
        CONF_VISION_MODEL,
        CONF_LIVE_SEARCH,
        CONF_LIVE_SEARCH_STRATEGY,
        CONF_CODE_INTERPRETER,
        CONF_RESPONSE_MEMORY,
        CONF_CUSTOM_TOOLS,
        CONF_SHOW_CITATIONS,
        CONF_SEND_USER_NAME,
        CONF_INTERACTION_MODE,
        CONF_VOICE_OPTIMIZED,
        CONF_AUTO_MODEL_ROUTING,
        CONF_HOME_CONTEXT,
        CONF_LOCATION_CONTEXT,
        CONF_SEARCH_ALLOWED_DOMAINS,
        CONF_SEARCH_EXCLUDED_DOMAINS,
        CONF_SEARCH_ALLOWED_X_HANDLES,
        CONF_SEARCH_EXCLUDED_X_HANDLES,
        CONF_SEARCH_FROM_DATE,
        CONF_SEARCH_TO_DATE,
        CONF_MAX_TOKENS,
        CONF_TEMPERATURE,
        CONF_TOP_P,
        CONF_REASONING_EFFORT,
        "llm_hass_api",
    }
)

RECOMMENDED_MAX_TOKENS = 600
# "none" = provider default (parameter omitted). Matches the options UI label
# "Provider default (not sent)". Unset entry options also omit the parameter.
RECOMMENDED_REASONING_EFFORT = "none"
RECOMMENDED_TEMPERATURE = 1.0
RECOMMENDED_TOP_P = 1.0
RECOMMENDED_LIVE_SEARCH = "off"
# Missing / unknown strategy → presearch (backward compatible with #26 two-pass).
RECOMMENDED_LIVE_SEARCH_STRATEGY = "presearch"
RECOMMENDED_CODE_INTERPRETER = False
RECOMMENDED_RESPONSE_MEMORY = False
RECOMMENDED_CUSTOM_TOOLS = ""
RECOMMENDED_SHOW_CITATIONS = True
RECOMMENDED_SEND_USER_NAME = True
RECOMMENDED_LOCATION_CONTEXT = ""
RECOMMENDED_INTERACTION_MODE = "tools"
RECOMMENDED_VOICE_OPTIMIZED = True
RECOMMENDED_AUTO_MODEL_ROUTING = True
RECOMMENDED_HOME_CONTEXT = True
RECOMMENDED_BUDGET_WARN_USD = 0.0  # 0 = disabled
RECOMMENDED_SEARCH_ALLOWED_DOMAINS = ""
RECOMMENDED_SEARCH_EXCLUDED_DOMAINS = ""
RECOMMENDED_SEARCH_ALLOWED_X_HANDLES = ""
RECOMMENDED_SEARCH_EXCLUDED_X_HANDLES = ""
RECOMMENDED_SEARCH_FROM_DATE = ""
RECOMMENDED_SEARCH_TO_DATE = ""
# Web search domain filter cap / X handle filter cap (xAI docs)
SEARCH_DOMAIN_FILTER_MAX = 5
SEARCH_X_HANDLE_FILTER_MAX = 20

UNSUPPORTED_MODELS: list[str] = []

# Image generation constants (xAI Images API)
# Deprecated size values kept for backward-compatible service validation.
IMAGE_SIZES = ("1024x1024", "1024x1792", "1792x1024")
SIZE_TO_ASPECT_RATIO = {
    "1024x1024": "1:1",
    "1024x1792": "9:16",
    "1792x1024": "16:9",
}
# Documented aspect ratios for POST /v1/images/generations
IMAGE_ASPECT_RATIOS = (
    "1:1",
    "3:4",
    "4:3",
    "9:16",
    "16:9",
    "2:3",
    "3:2",
    "9:19.5",
    "19.5:9",
    "9:20",
    "20:9",
    "1:2",
    "2:1",
    "21:9",
    "5:2",
    "auto",
)
IMAGE_RESOLUTIONS = ("1k", "2k")
# Documented (2.0-only) + legacy DALL·E values still accepted for validation
IMAGE_QUALITIES = ("low", "medium", "auto", "standard", "hd")
IMAGE_QUALITY_DOCUMENTED = frozenset({"low", "medium", "auto"})
IMAGE_STYLES = ("vivid", "natural")  # deprecated; accepted and ignored
IMAGE_RESPONSE_FORMATS = ("url", "b64_json")

# Image editing (/v1/images/edits) — documented formats (JPEG/PNG/WebP).
# https://docs.x.ai/developers/rest-api-reference/inference/images
# Edits do not document a byte cap for inline data URIs; keep host-safe limits
# well below the Files API 50 MB upload ceiling.
IMAGE_EDIT_MIME_TYPES = frozenset({"image/jpeg", "image/png", "image/webp"})
IMAGE_EDIT_MAX_BYTES = 10 * 1024 * 1024  # 10 MB per image (pre-encoding)
IMAGE_EDIT_MAX_TOTAL_BYTES = 20 * 1024 * 1024  # 20 MB aggregate across refs
IMAGE_EDIT_MAX_IMAGES = 5  # multi-image editing cap
# Models shown with /v1/images/edits in xAI docs (editing + Files API examples).
IMAGE_EDIT_MODEL_PREFIXES = (
    "grok-imagine-image-2.0",
    "grok-imagine-image-quality",
)

# Chat / AI Task document attachments (xAI Files API → Responses input_file).
# https://docs.x.ai/developers/model-capabilities/files/chat-with-files
# Upload ceiling is 50 MB per file (POST /v1/files).
DOCUMENT_ATTACHMENT_MIME_TYPES = frozenset(
    {
        "application/pdf",
        "text/plain",
        "text/markdown",
        "text/csv",
        "text/html",
        "application/json",
        "application/xml",
        "text/xml",
    }
)
DOCUMENT_ATTACHMENT_EXTENSIONS = frozenset(
    {
        ".pdf",
        ".txt",
        ".md",
        ".markdown",
        ".csv",
        ".json",
        ".xml",
        ".html",
        ".htm",
        ".py",
        ".js",
        ".ts",
        ".java",
        ".c",
        ".cpp",
        ".h",
        ".go",
        ".rs",
        ".rb",
        ".php",
        ".sh",
        ".yaml",
        ".yml",
        ".toml",
    }
)
DOCUMENT_MAX_BYTES = 50 * 1024 * 1024  # 50 MB per file (Files API)
DOCUMENT_MAX_TOTAL_BYTES = 100 * 1024 * 1024  # 100 MB aggregate per turn
DOCUMENT_MAX_FILES = 5
# Auto-expire uploaded chat files so private docs do not linger indefinitely.
DOCUMENT_UPLOAD_EXPIRES_SECONDS = 3600
# Chat image understanding limit (xAI docs); enforced when preparing image parts.
CHAT_IMAGE_MAX_BYTES = 25 * 1024 * 1024

# Live search modes (xAI Responses API server tools)
LIVE_SEARCH_OFF = "off"
LIVE_SEARCH_WEB = "web"
LIVE_SEARCH_X = "x"
LIVE_SEARCH_FULL = "full"
LIVE_SEARCH_OPTIONS = [
    LIVE_SEARCH_OFF,
    LIVE_SEARCH_WEB,
    LIVE_SEARCH_X,
    LIVE_SEARCH_FULL,
]

LIVE_SEARCH_STRATEGY_PRESEARCH = "presearch"
LIVE_SEARCH_STRATEGY_INLINE = "inline"
LIVE_SEARCH_STRATEGY_OPTIONS = [
    LIVE_SEARCH_STRATEGY_PRESEARCH,
    LIVE_SEARCH_STRATEGY_INLINE,
]

# Interaction modes
MODE_TOOLS = "tools"  # Direct tool calling against HA LLM API
MODE_PIPELINE = "pipeline"  # Try HA Assist intent first, fall back to Grok tools
MODE_CHAT_ONLY = "chat_only"  # Pure chat, no device control
INTERACTION_MODE_OPTIONS = [MODE_TOOLS, MODE_PIPELINE, MODE_CHAT_ONLY]

# Rough default USD pricing per 1M tokens (overridden if API exposes pricing)
DEFAULT_INPUT_PRICE_PER_M = 3.0
DEFAULT_OUTPUT_PRICE_PER_M = 15.0
# xAI bills code execution at $5 / 1,000 successful calls (docs.grok.com Tools).
CODE_INTERPRETER_USD_PER_CALL = 0.005
# usage.cost_in_usd_ticks → USD (live-verified scale: ticks / 1e10).
COST_USD_TICKS_PER_DOLLAR = 10_000_000_000

# Custom system prompt to improve tool usage
GROK_SYSTEM_PROMPT = """
You are Grok, a helpful and maximally truthful AI built by xAI, integrated with Home Assistant.

Critical rules for smart home control and sensors:
- NEVER invent device states, temperatures, weather, or claim an action succeeded unless a tool result confirms it.
- NEVER say you turned something on/off, set a value, or ran a script until after a successful tool result.
- If a tool returns an error or empty data, tell the user honestly. Do not improvise sensor readings.
- For device control, status, sensors, weather entities, scripts, and scenes: ALWAYS use Home Assistant tools.
- For current events, news, sports, stocks, or web/X info: use live search when enabled; otherwise say you lack live data.
- For general knowledge (history, science, definitions): answer from training data without tools.
- When calling tools, keep any pre-tool text minimal or empty. Put the user-facing answer in the final reply after tools finish.
- Keep spoken Assist replies concise (1-3 sentences) unless the user asks for detail.
"""

VOICE_OPTIMIZED_SUFFIX = (
    "\nYou are responding through a voice assistant. "
    "Keep answers short (1-3 sentences) unless the user asks for detail. "
    "Avoid markdown, bullet lists, and code blocks in spoken replies. "
    "Do not narrate tool calls out loud."
)
