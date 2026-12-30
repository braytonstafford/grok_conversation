"""Config flow for Grok Conversation integration."""

from __future__ import annotations

from collections.abc import Mapping
import hashlib
import logging
from types import MappingProxyType
from typing import Any, cast

import openai
import voluptuous as vol

from homeassistant.config_entries import (
    ConfigEntry,
    ConfigFlow,
    ConfigFlowResult,
    ConfigSubentryFlow,
    OptionsFlow,
    SubentryFlowResult,
)
from homeassistant.const import CONF_API_KEY, CONF_LLM_HASS_API, CONF_NAME
from homeassistant.core import HomeAssistant, callback
from homeassistant.helpers import llm
from homeassistant.helpers.aiohttp_client import async_get_clientsession
from homeassistant.helpers.httpx_client import get_async_client
from homeassistant.helpers.selector import (
    NumberSelector,
    NumberSelectorConfig,
    SelectOptionDict,
    SelectSelector,
    SelectSelectorConfig,
    SelectSelectorMode,
    TemplateSelector,
    TextSelector,
    TextSelectorConfig,
)
from homeassistant.helpers.typing import VolDictType

from .const import (
    CONF_AUTO_MODEL_ROUTING,
    CONF_BUDGET_WARN_USD,
    CONF_CHAT_MODEL,
    CONF_FALLBACK_MODEL,
    CONF_FAST_MODEL,
    CONF_HOME_CONTEXT,
    CONF_IMAGE_MODEL,
    CONF_INTERACTION_MODE,
    CONF_CODE_INTERPRETER,
    CONF_CUSTOM_TOOLS,
    CONF_RESPONSE_MEMORY,
    CONF_LIVE_SEARCH,
    CONF_LIVE_SEARCH_STRATEGY,
    CONF_LOCATION_CONTEXT,
    CONF_MAX_TOKENS,
    CONF_PROMPT,
    CONF_REASONING_EFFORT,
    CONF_RECOMMENDED,
    CONF_SEARCH_ALLOWED_DOMAINS,
    CONF_SEARCH_ALLOWED_X_HANDLES,
    CONF_SEARCH_EXCLUDED_DOMAINS,
    CONF_SEARCH_EXCLUDED_X_HANDLES,
    CONF_SEARCH_FROM_DATE,
    CONF_SEARCH_TO_DATE,
    CONF_SEND_USER_NAME,
    CONF_SHOW_CITATIONS,
    CONF_TEMPERATURE,
    CONF_TOP_P,
    CONF_VISION_MODEL,
    CONF_VOICE_OPTIMIZED,
    CONVERSATION_OPTION_KEYS,
    DEFAULT_AI_TASK_NAME,
    DEFAULT_CONVERSATION_NAME,
    DOMAIN,
    GROK_SYSTEM_PROMPT,
    MODE_CHAT_ONLY,
    MODE_PIPELINE,
    MODE_TOOLS,
    RECOMMENDED_AI_TASK_OPTIONS,
    RECOMMENDED_AI_TASK_MAX_TOKENS,
    RECOMMENDED_AUTO_MODEL_ROUTING,
    RECOMMENDED_BUDGET_WARN_USD,
    RECOMMENDED_CHAT_MODEL,
    RECOMMENDED_FALLBACK_MODEL,
    RECOMMENDED_FAST_MODEL,
    RECOMMENDED_HOME_CONTEXT,
    RECOMMENDED_IMAGE_GENERATION_MODEL,
    RECOMMENDED_INTERACTION_MODE,
    RECOMMENDED_CODE_INTERPRETER,
    RECOMMENDED_CUSTOM_TOOLS,
    RECOMMENDED_RESPONSE_MEMORY,
    RECOMMENDED_LIVE_SEARCH,
    RECOMMENDED_LIVE_SEARCH_STRATEGY,
    RECOMMENDED_MAX_TOKENS,
    RECOMMENDED_REASONING_EFFORT,
    RECOMMENDED_SEARCH_ALLOWED_DOMAINS,
    RECOMMENDED_SEARCH_ALLOWED_X_HANDLES,
    RECOMMENDED_SEARCH_EXCLUDED_DOMAINS,
    RECOMMENDED_SEARCH_EXCLUDED_X_HANDLES,
    RECOMMENDED_SEARCH_FROM_DATE,
    RECOMMENDED_SEARCH_TO_DATE,
    RECOMMENDED_SEND_USER_NAME,
    RECOMMENDED_SHOW_CITATIONS,
    RECOMMENDED_TEMPERATURE,
    RECOMMENDED_TOP_P,
    RECOMMENDED_VISION_MODEL,
    RECOMMENDED_VOICE_OPTIMIZED,
    RETIRED_CHAT_MODELS,
    RETIRED_MODELS,
    RETIRED_VISION_MODELS,
    UNSUPPORTED_MODELS,
    effective_model_choice,
)
from .api_helpers import (
    async_list_chat_models,
    is_chat_model_id,
    is_xai_auth_error,
    normalize_search_date,
)
from .custom_tools import validate_custom_tools_option
from .voice_const import (
    CONF_ENABLE_STT,
    CONF_ENABLE_TTS,
    CONF_STT_FILLER_WORDS,
    CONF_STT_KEYTERMS,
    CONF_STT_LANGUAGE,
    CONF_STT_VAD_THRESHOLD,
    CONF_TTS_LANGUAGE,
    CONF_TTS_SPEED,
    CONF_TTS_VOICE,
    RECOMMENDED_ENABLE_STT,
    RECOMMENDED_ENABLE_TTS,
    RECOMMENDED_STT_FILLER_WORDS,
    RECOMMENDED_STT_KEYTERMS,
    RECOMMENDED_STT_LANGUAGE,
    RECOMMENDED_STT_VAD_THRESHOLD,
    RECOMMENDED_TTS_LANGUAGE,
    RECOMMENDED_TTS_SPEED,
    RECOMMENDED_TTS_VOICE,
    STT_LANGUAGES,
    TTS_LANGUAGES,
    XAI_VOICES,
)
from .voice_api import async_validate_voice_access

_LOGGER = logging.getLogger(__name__)

STEP_USER_DATA_SCHEMA = vol.Schema(
    {
        vol.Required(CONF_API_KEY): str,
    }
)

RECOMMENDED_CONVERSATION_OPTIONS = {
    CONF_RECOMMENDED: True,
    CONF_PROMPT: GROK_SYSTEM_PROMPT,
    CONF_CHAT_MODEL: RECOMMENDED_CHAT_MODEL,
    CONF_FAST_MODEL: RECOMMENDED_FAST_MODEL,
    CONF_FALLBACK_MODEL: RECOMMENDED_FALLBACK_MODEL,
    CONF_VISION_MODEL: RECOMMENDED_VISION_MODEL,
    CONF_LIVE_SEARCH: RECOMMENDED_LIVE_SEARCH,
    CONF_LIVE_SEARCH_STRATEGY: RECOMMENDED_LIVE_SEARCH_STRATEGY,
    CONF_CODE_INTERPRETER: RECOMMENDED_CODE_INTERPRETER,
    CONF_RESPONSE_MEMORY: RECOMMENDED_RESPONSE_MEMORY,
    CONF_CUSTOM_TOOLS: RECOMMENDED_CUSTOM_TOOLS,
    CONF_SHOW_CITATIONS: RECOMMENDED_SHOW_CITATIONS,
    CONF_SEND_USER_NAME: RECOMMENDED_SEND_USER_NAME,
    CONF_INTERACTION_MODE: RECOMMENDED_INTERACTION_MODE,
    CONF_VOICE_OPTIMIZED: RECOMMENDED_VOICE_OPTIMIZED,
    CONF_AUTO_MODEL_ROUTING: RECOMMENDED_AUTO_MODEL_ROUTING,
    CONF_HOME_CONTEXT: RECOMMENDED_HOME_CONTEXT,
    CONF_SEARCH_ALLOWED_DOMAINS: RECOMMENDED_SEARCH_ALLOWED_DOMAINS,
    CONF_SEARCH_EXCLUDED_DOMAINS: RECOMMENDED_SEARCH_EXCLUDED_DOMAINS,
    CONF_SEARCH_ALLOWED_X_HANDLES: RECOMMENDED_SEARCH_ALLOWED_X_HANDLES,
    CONF_SEARCH_EXCLUDED_X_HANDLES: RECOMMENDED_SEARCH_EXCLUDED_X_HANDLES,
    CONF_SEARCH_FROM_DATE: RECOMMENDED_SEARCH_FROM_DATE,
    CONF_SEARCH_TO_DATE: RECOMMENDED_SEARCH_TO_DATE,
}

RECOMMENDED_PARENT_OPTIONS = {
    CONF_ENABLE_TTS: RECOMMENDED_ENABLE_TTS,
    CONF_ENABLE_STT: RECOMMENDED_ENABLE_STT,
    CONF_TTS_VOICE: RECOMMENDED_TTS_VOICE,
    CONF_TTS_LANGUAGE: RECOMMENDED_TTS_LANGUAGE,
    CONF_TTS_SPEED: RECOMMENDED_TTS_SPEED,
    CONF_STT_LANGUAGE: RECOMMENDED_STT_LANGUAGE,
    CONF_STT_KEYTERMS: RECOMMENDED_STT_KEYTERMS,
    CONF_STT_FILLER_WORDS: RECOMMENDED_STT_FILLER_WORDS,
    CONF_STT_VAD_THRESHOLD: RECOMMENDED_STT_VAD_THRESHOLD,
    CONF_BUDGET_WARN_USD: RECOMMENDED_BUDGET_WARN_USD,
}

# Combined defaults kept for migrations / tests that still seed a flat options dict.
RECOMMENDED_OPTIONS = {
    **RECOMMENDED_CONVERSATION_OPTIONS,
    **RECOMMENDED_PARENT_OPTIONS,
}


def extract_conversation_options(
    options: dict[str, Any] | MappingProxyType[str, Any],
) -> dict[str, Any]:
    """Copy Assist/conversation keys from a flat options dict."""
    data = {
        key: options[key]
        for key in CONVERSATION_OPTION_KEYS
        if key in options
    }
    # Ensure recommended defaults for keys missing from older entries.
    for key, value in RECOMMENDED_CONVERSATION_OPTIONS.items():
        data.setdefault(key, value)
    return data


def extract_parent_options(
    options: dict[str, Any] | MappingProxyType[str, Any],
) -> dict[str, Any]:
    """Copy TTS/STT/budget keys from a flat options dict.

    Unknown non-conversation keys are preserved so custom / future options
    are not dropped during the minor-4 split.
    """
    data = dict(RECOMMENDED_PARENT_OPTIONS)
    for key in RECOMMENDED_PARENT_OPTIONS:
        if key in options:
            data[key] = options[key]
    for key, value in options.items():
        if key in CONVERSATION_OPTION_KEYS or key in data:
            continue
        data[key] = value
    return data


def api_key_unique_id(api_key: str) -> str:
    """Stable unique_id for an xAI API key (never store the raw key as unique_id)."""
    return hashlib.sha256(api_key.encode("utf-8")).hexdigest()


async def validate_input(hass: HomeAssistant, data: dict[str, Any]) -> dict[str, Any]:
    """Validate the user input allows us to connect. Returns voice probe info."""
    client = openai.AsyncOpenAI(
        api_key=data[CONF_API_KEY],
        base_url="https://api.x.ai/v1",
        # Legacy HTTPX clients are supported at runtime only (openai 3.x / HTTPX2).
        http_client=cast(Any, get_async_client(hass)),
    )
    # AsyncOpenAI.models.list must be awaited; an executor job would only
    # create a coroutine and never send the request.
    await client.models.list(timeout=10.0)

    session = async_get_clientsession(hass)
    voice_ok, voice_detail = await async_validate_voice_access(
        session, data[CONF_API_KEY]
    )
    return {"voice_ok": voice_ok, "voice_detail": voice_detail}


class OpenAIConfigFlow(ConfigFlow, domain=DOMAIN):
    """Handle a config flow for Grok Conversation."""

    VERSION = 1
    MINOR_VERSION = 4

    async def async_step_user(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Handle the initial step."""
        if user_input is None:
            return self.async_show_form(
                step_id="user", data_schema=STEP_USER_DATA_SCHEMA
            )

        errors: dict[str, str] = {}
        description_placeholders: dict[str, str] = {}

        try:
            info = await validate_input(self.hass, user_input)
        except openai.APIConnectionError:
            errors["base"] = "cannot_connect"
        except Exception as err:  # noqa: BLE001
            if is_xai_auth_error(err):
                errors["base"] = "invalid_auth"
            else:
                _LOGGER.error(
                    "Unexpected exception during validation: %s status=%s",
                    type(err).__name__,
                    getattr(err, "status_code", None),
                )
                _LOGGER.debug(
                    "Unexpected exception during validation detail",
                    exc_info=True,
                )
                errors["base"] = "unknown"
        else:
            await self.async_set_unique_id(
                api_key_unique_id(user_input[CONF_API_KEY])
            )
            self._abort_if_unique_id_configured()
            # Also reject legacy entries that share the key but lack unique_id.
            for entry in self._async_current_entries():
                if entry.data.get(CONF_API_KEY) == user_input[CONF_API_KEY]:
                    return self.async_abort(reason="already_configured")

            if not info.get("voice_ok"):
                _LOGGER.warning(
                    "xAI key valid for chat but Voice API check failed"
                )
                _LOGGER.debug(
                    "xAI Voice API check failed detail: %s",
                    info.get("voice_detail"),
                )
                # Still create — conversation works; TTS/STT may need key permissions
            return self.async_create_entry(
                title="xAI Grok",
                data=user_input,
                options=dict(RECOMMENDED_PARENT_OPTIONS),
                subentries=[
                    {
                        "subentry_type": "conversation",
                        "data": dict(RECOMMENDED_CONVERSATION_OPTIONS),
                        "title": DEFAULT_CONVERSATION_NAME,
                        "unique_id": None,
                    },
                    {
                        "subentry_type": "ai_task_data",
                        "data": dict(RECOMMENDED_AI_TASK_OPTIONS),
                        "title": DEFAULT_AI_TASK_NAME,
                        "unique_id": None,
                    },
                ],
            )

        return self.async_show_form(
            step_id="user",
            data_schema=STEP_USER_DATA_SCHEMA,
            errors=errors,
            description_placeholders=description_placeholders,
        )

    async def async_step_reauth(
        self, entry_data: Mapping[str, Any]
    ) -> ConfigFlowResult:
        """Perform reauth upon an API authentication error."""
        return await self.async_step_reauth_confirm()

    async def async_step_reauth_confirm(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Dialog that informs the user that reauth is required."""
        errors: dict[str, str] = {}

        if user_input is not None:
            try:
                await validate_input(self.hass, user_input)
            except openai.APIConnectionError:
                errors["base"] = "cannot_connect"
            except Exception as err:  # noqa: BLE001
                if is_xai_auth_error(err):
                    errors["base"] = "invalid_auth"
                else:
                    _LOGGER.error(
                        "Unexpected exception during reauth: %s status=%s",
                        type(err).__name__,
                        getattr(err, "status_code", None),
                    )
                    _LOGGER.debug(
                        "Unexpected exception during reauth detail",
                        exc_info=True,
                    )
                    errors["base"] = "unknown"
            else:
                reauth_entry = self._get_reauth_entry()
                new_unique_id = api_key_unique_id(user_input[CONF_API_KEY])
                for entry in self._async_current_entries():
                    if entry.entry_id == reauth_entry.entry_id:
                        continue
                    if (
                        entry.unique_id == new_unique_id
                        or entry.data.get(CONF_API_KEY) == user_input[CONF_API_KEY]
                    ):
                        return self.async_abort(reason="already_configured")
                return self.async_update_reload_and_abort(
                    reauth_entry,
                    data_updates=user_input,
                    unique_id=new_unique_id,
                )

        return self.async_show_form(
            step_id="reauth_confirm",
            data_schema=STEP_USER_DATA_SCHEMA,
            errors=errors,
        )

    @staticmethod
    def async_get_options_flow(
        config_entry: ConfigEntry,
    ) -> OptionsFlow:
        """Create the options flow."""
        return OpenAIOptionsFlow(config_entry)

    @classmethod
    @callback
    def async_get_supported_subentry_types(
        cls, config_entry: ConfigEntry
    ) -> dict[str, type[ConfigSubentryFlow]]:
        """Return subentries supported by this integration."""
        return {
            "conversation": GrokConversationSubentryFlowHandler,
            "ai_task_data": GrokAITaskSubentryFlowHandler,
        }


class OpenAIOptionsFlow(OptionsFlow):
    """Parent entry options: TTS / STT / budget (Assist lives on conversation subentries)."""

    def __init__(self, config_entry: ConfigEntry) -> None:
        """Initialize options flow (config_entry also injected by HA as self.config_entry)."""
        self._config_entry = config_entry

    async def async_step_init(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Manage parent (voice / budget) options."""
        options: dict[str, Any] | MappingProxyType[str, Any] = self.config_entry.options

        if user_input is not None:
            # Preserve any legacy Assist keys still on the parent until cleaned up.
            merged = {
                key: value
                for key, value in dict(options).items()
                if key in CONVERSATION_OPTION_KEYS
            }
            merged.update(user_input)
            return self.async_create_entry(title="", data=merged)

        schema = parent_config_option_schema(options)
        return self.async_show_form(
            step_id="init",
            data_schema=vol.Schema(schema),
        )


def _resolve_llm_hass_api(
    hass: HomeAssistant, llm_hass_api: Any, errors: dict[str, str]
) -> Any | None:
    """Normalize / validate llm_hass_api selection; mutate errors on failure."""
    if not llm_hass_api:
        return None
    try:
        available_apis = list(llm.async_get_apis(hass))
        available_api_ids = {api.id for api in available_apis}
        available_by_name = {
            (api.name or "").strip().lower(): api.id for api in available_apis
        }
    except Exception as err:  # noqa: BLE001
        _LOGGER.error(
            "Error getting available LLM APIs: %s", type(err).__name__
        )
        _LOGGER.debug("Error getting available LLM APIs detail: %s", err)
        available_apis = []
        available_api_ids = set()
        available_by_name = {}

    if isinstance(llm_hass_api, str):
        api_list = [llm_hass_api]
    elif isinstance(llm_hass_api, list):
        api_list = list(llm_hass_api)
    else:
        api_list = []

    if "none" in api_list:
        api_list.remove("none")

    resolved: list[str] = []
    for api_id in api_list:
        if api_id in available_api_ids:
            resolved.append(api_id)
            continue
        by_name = available_by_name.get(str(api_id).strip().lower())
        if by_name:
            resolved.append(by_name)
            continue
        key = str(api_id).strip().lower()
        if key in {"assist", "home assistant", "homeassistant"} and available_apis:
            pick = next(
                (
                    a.id
                    for a in available_apis
                    if "assist" in a.id.lower()
                    or "assist" in (a.name or "").lower()
                    or a.id == "homeassistant"
                ),
                available_apis[0].id,
            )
            resolved.append(pick)
            continue
        resolved.append(api_id)

    seen: set[str] = set()
    api_list = []
    for api_id in resolved:
        if api_id not in seen:
            seen.add(api_id)
            api_list.append(api_id)

    if not api_list:
        return None

    invalid_apis = [api_id for api_id in api_list if api_id not in available_api_ids]
    if invalid_apis and available_api_ids:
        api_list = [a for a in api_list if a in available_api_ids]
        if not api_list:
            errors[CONF_LLM_HASS_API] = "llm_api_not_found"
            _LOGGER.warning(
                "LLM API(s) not found: %s. Available: %s",
                invalid_apis,
                available_api_ids,
            )
            return None
        return api_list
    if invalid_apis and not available_api_ids:
        _LOGGER.warning(
            "No LLM APIs registered yet; saving selection %s",
            api_list,
        )
    return api_list


def _validate_conversation_models(
    user_input: dict[str, Any], errors: dict[str, str]
) -> None:
    """Validate chat/vision model picks and search date range."""
    for model_key in (CONF_CHAT_MODEL, CONF_FAST_MODEL, CONF_FALLBACK_MODEL):
        model_val = user_input.get(model_key)
        if not model_val:
            continue
        if model_val in RETIRED_CHAT_MODELS:
            errors[model_key] = "model_retired"
        elif model_val in UNSUPPORTED_MODELS or not is_chat_model_id(str(model_val)):
            errors[model_key] = "model_not_supported"

    vision_val = user_input.get(CONF_VISION_MODEL)
    if vision_val in RETIRED_VISION_MODELS:
        errors[CONF_VISION_MODEL] = "model_retired"
    elif vision_val and (
        vision_val in UNSUPPORTED_MODELS or not is_chat_model_id(str(vision_val))
    ):
        errors[CONF_VISION_MODEL] = "model_not_supported"

    raw_from = str(user_input.get(CONF_SEARCH_FROM_DATE, "") or "").strip()
    raw_to = str(user_input.get(CONF_SEARCH_TO_DATE, "") or "").strip()
    norm_from = normalize_search_date(raw_from) if raw_from else None
    norm_to = normalize_search_date(raw_to) if raw_to else None
    if raw_from and norm_from is None:
        errors[CONF_SEARCH_FROM_DATE] = "search_date_invalid"
    if raw_to and norm_to is None:
        errors[CONF_SEARCH_TO_DATE] = "search_date_invalid"
    if (
        norm_from
        and norm_to
        and CONF_SEARCH_FROM_DATE not in errors
        and CONF_SEARCH_TO_DATE not in errors
        and norm_from > norm_to
    ):
        errors[CONF_SEARCH_FROM_DATE] = "search_date_range_invalid"
        errors[CONF_SEARCH_TO_DATE] = "search_date_range_invalid"

    custom_tools_error = validate_custom_tools_option(
        user_input.get(CONF_CUSTOM_TOOLS)
    )
    if custom_tools_error:
        errors[CONF_CUSTOM_TOOLS] = custom_tools_error


def _model_select(
    models: list[str],
    current: str | None,
    default: str,
) -> SelectSelector:
    """Build a dropdown of live chat models; allow typing a custom id."""
    opts = [m for m in models if m not in RETIRED_MODELS]
    cur = effective_model_choice(current, default)
    if cur and cur not in opts:
        opts = [cur, *opts]
    if default not in opts:
        opts = [default, *opts]
    return SelectSelector(
        SelectSelectorConfig(
            options=[SelectOptionDict(value=m, label=m) for m in opts],
            mode=SelectSelectorMode.DROPDOWN,
            custom_value=True,
        )
    )


def parent_config_option_schema(
    options: dict[str, Any] | MappingProxyType[str, Any],
) -> VolDictType:
    """Return schema for parent entry TTS/STT/budget options."""
    return {
        vol.Optional(
            CONF_ENABLE_TTS,
            description={
                "suggested_value": options.get(CONF_ENABLE_TTS, RECOMMENDED_ENABLE_TTS)
            },
            default=options.get(CONF_ENABLE_TTS, RECOMMENDED_ENABLE_TTS),
        ): bool,
        vol.Optional(
            CONF_ENABLE_STT,
            description={
                "suggested_value": options.get(CONF_ENABLE_STT, RECOMMENDED_ENABLE_STT)
            },
            default=options.get(CONF_ENABLE_STT, RECOMMENDED_ENABLE_STT),
        ): bool,
        vol.Optional(
            CONF_TTS_VOICE,
            description={
                "suggested_value": options.get(CONF_TTS_VOICE, RECOMMENDED_TTS_VOICE)
            },
            default=options.get(CONF_TTS_VOICE, RECOMMENDED_TTS_VOICE),
        ): SelectSelector(
            SelectSelectorConfig(
                options=[
                    SelectOptionDict(value=vid, label=label)
                    for vid, label in sorted(
                        XAI_VOICES.items(), key=lambda x: x[1].lower()
                    )
                ],
                mode=SelectSelectorMode.DROPDOWN,
            )
        ),
        vol.Optional(
            CONF_TTS_LANGUAGE,
            description={
                "suggested_value": options.get(
                    CONF_TTS_LANGUAGE, RECOMMENDED_TTS_LANGUAGE
                )
            },
            default=options.get(CONF_TTS_LANGUAGE, RECOMMENDED_TTS_LANGUAGE),
        ): SelectSelector(
            SelectSelectorConfig(
                options=[
                    SelectOptionDict(value=code, label=code)
                    for code in TTS_LANGUAGES
                    if code != "auto"
                ]
                + [SelectOptionDict(value="auto", label="auto (detect)")],
                mode=SelectSelectorMode.DROPDOWN,
            )
        ),
        vol.Optional(
            CONF_TTS_SPEED,
            description={
                "suggested_value": options.get(CONF_TTS_SPEED, RECOMMENDED_TTS_SPEED)
            },
            default=options.get(CONF_TTS_SPEED, RECOMMENDED_TTS_SPEED),
        ): NumberSelector(NumberSelectorConfig(min=0.7, max=1.5, step=0.05)),
        vol.Optional(
            CONF_STT_LANGUAGE,
            description={
                "suggested_value": options.get(
                    CONF_STT_LANGUAGE, RECOMMENDED_STT_LANGUAGE
                )
            },
            default=options.get(CONF_STT_LANGUAGE, RECOMMENDED_STT_LANGUAGE),
        ): SelectSelector(
            SelectSelectorConfig(
                options=[
                    SelectOptionDict(value=code, label=code) for code in STT_LANGUAGES
                ],
                mode=SelectSelectorMode.DROPDOWN,
            )
        ),
        vol.Optional(
            CONF_STT_KEYTERMS,
            description={
                "suggested_value": options.get(
                    CONF_STT_KEYTERMS, RECOMMENDED_STT_KEYTERMS
                )
            },
            default=options.get(CONF_STT_KEYTERMS, RECOMMENDED_STT_KEYTERMS),
        ): TextSelector(TextSelectorConfig(multiline=True)),
        vol.Optional(
            CONF_STT_FILLER_WORDS,
            description={
                "suggested_value": options.get(
                    CONF_STT_FILLER_WORDS, RECOMMENDED_STT_FILLER_WORDS
                )
            },
            default=options.get(CONF_STT_FILLER_WORDS, RECOMMENDED_STT_FILLER_WORDS),
        ): bool,
        vol.Optional(
            CONF_STT_VAD_THRESHOLD,
            description={
                "suggested_value": options.get(
                    CONF_STT_VAD_THRESHOLD, RECOMMENDED_STT_VAD_THRESHOLD
                )
            },
            default=options.get(CONF_STT_VAD_THRESHOLD, RECOMMENDED_STT_VAD_THRESHOLD),
        ): NumberSelector(NumberSelectorConfig(min=0, max=1, step=0.05)),
        vol.Optional(
            CONF_BUDGET_WARN_USD,
            description={
                "suggested_value": options.get(
                    CONF_BUDGET_WARN_USD, RECOMMENDED_BUDGET_WARN_USD
                )
            },
            default=options.get(CONF_BUDGET_WARN_USD, RECOMMENDED_BUDGET_WARN_USD),
        ): NumberSelector(
            NumberSelectorConfig(min=0, max=10000, step=0.5, unit_of_measurement="USD")
        ),
    }


def openai_config_option_schema(
    hass: HomeAssistant,
    options: dict[str, Any] | MappingProxyType[str, Any],
    chat_models: list[str] | None = None,
    *,
    include_voice: bool = False,
) -> VolDictType:
    """Return a schema for Grok conversation (Assist) options."""
    models = chat_models or [
        RECOMMENDED_CHAT_MODEL,
        RECOMMENDED_FAST_MODEL,
        RECOMMENDED_FALLBACK_MODEL,
        RECOMMENDED_VISION_MODEL,
    ]
    models = [m for m in models if m not in RETIRED_MODELS]

    hass_apis: list[SelectOptionDict] = [
        SelectOptionDict(
            label="No control",
            value="none",
        )
    ]
    hass_apis.extend(
        SelectOptionDict(
            label=api.name,
            value=api.id,
        )
        for api in llm.async_get_apis(hass)
    )

    live_search_opts = [
        SelectOptionDict(value="off", label="Off"),
        SelectOptionDict(value="web", label="Web Search"),
        SelectOptionDict(value="x", label="X Search"),
        SelectOptionDict(value="full", label="Full (Web + X)"),
    ]
    mode_opts = [
        SelectOptionDict(value=MODE_TOOLS, label="Tool Control (default)"),
        SelectOptionDict(
            value=MODE_PIPELINE, label="Intelligent Pipeline (HA intent → Grok)"
        ),
        SelectOptionDict(value=MODE_CHAT_ONLY, label="Chat Only (no device control)"),
    ]

    chat_default = effective_model_choice(
        options.get(CONF_CHAT_MODEL), RECOMMENDED_CHAT_MODEL
    )
    fast_default = effective_model_choice(
        options.get(CONF_FAST_MODEL), RECOMMENDED_FAST_MODEL
    )
    fallback_default = effective_model_choice(
        options.get(CONF_FALLBACK_MODEL), RECOMMENDED_FALLBACK_MODEL
    )
    vision_default = effective_model_choice(
        options.get(CONF_VISION_MODEL), RECOMMENDED_VISION_MODEL
    )

    schema: VolDictType = {
        vol.Optional(
            CONF_PROMPT,
            description={
                "suggested_value": options.get(CONF_PROMPT, GROK_SYSTEM_PROMPT)
            },
        ): TemplateSelector(),
        # --- Models (always visible; populated from live xAI /v1/models) ---
        vol.Optional(
            CONF_CHAT_MODEL,
            description={"suggested_value": chat_default},
            default=chat_default,
        ): _model_select(models, chat_default, RECOMMENDED_CHAT_MODEL),
        vol.Optional(
            CONF_FAST_MODEL,
            description={"suggested_value": fast_default},
            default=fast_default,
        ): _model_select(models, fast_default, RECOMMENDED_FAST_MODEL),
        vol.Optional(
            CONF_FALLBACK_MODEL,
            description={"suggested_value": fallback_default},
            default=fallback_default,
        ): _model_select(models, fallback_default, RECOMMENDED_FALLBACK_MODEL),
        vol.Optional(
            CONF_VISION_MODEL,
            description={"suggested_value": vision_default},
            default=vision_default,
        ): _model_select(models, vision_default, RECOMMENDED_VISION_MODEL),
        vol.Optional(
            CONF_LLM_HASS_API,
            description={"suggested_value": options.get(CONF_LLM_HASS_API)},
        ): SelectSelector(SelectSelectorConfig(options=hass_apis, multiple=True)),
        vol.Optional(
            CONF_INTERACTION_MODE,
            description={
                "suggested_value": options.get(
                    CONF_INTERACTION_MODE, RECOMMENDED_INTERACTION_MODE
                )
            },
            default=options.get(CONF_INTERACTION_MODE, RECOMMENDED_INTERACTION_MODE),
        ): SelectSelector(
            SelectSelectorConfig(
                options=mode_opts, mode=SelectSelectorMode.DROPDOWN
            )
        ),
        vol.Optional(
            CONF_LIVE_SEARCH,
            description={
                "suggested_value": options.get(
                    CONF_LIVE_SEARCH, RECOMMENDED_LIVE_SEARCH
                )
            },
            default=options.get(CONF_LIVE_SEARCH, RECOMMENDED_LIVE_SEARCH),
        ): SelectSelector(
            SelectSelectorConfig(
                options=live_search_opts, mode=SelectSelectorMode.DROPDOWN
            )
        ),
        vol.Optional(
            CONF_LIVE_SEARCH_STRATEGY,
            description={
                "suggested_value": options.get(
                    CONF_LIVE_SEARCH_STRATEGY, RECOMMENDED_LIVE_SEARCH_STRATEGY
                )
            },
            default=options.get(
                CONF_LIVE_SEARCH_STRATEGY, RECOMMENDED_LIVE_SEARCH_STRATEGY
            ),
        ): SelectSelector(
            SelectSelectorConfig(
                options=[
                    SelectOptionDict(
                        value="presearch",
                        label="Pre-search (legacy two-pass)",
                    ),
                    SelectOptionDict(
                        value="inline",
                        label="In-loop tools (model chooses web/X search)",
                    ),
                ],
                mode=SelectSelectorMode.DROPDOWN,
            )
        ),
        vol.Optional(
            CONF_CODE_INTERPRETER,
            description={
                "suggested_value": options.get(
                    CONF_CODE_INTERPRETER, RECOMMENDED_CODE_INTERPRETER
                )
            },
            default=options.get(
                CONF_CODE_INTERPRETER, RECOMMENDED_CODE_INTERPRETER
            ),
        ): bool,
        vol.Optional(
            CONF_RESPONSE_MEMORY,
            description={
                "suggested_value": options.get(
                    CONF_RESPONSE_MEMORY, RECOMMENDED_RESPONSE_MEMORY
                )
            },
            default=options.get(
                CONF_RESPONSE_MEMORY, RECOMMENDED_RESPONSE_MEMORY
            ),
        ): bool,
        vol.Optional(
            CONF_CUSTOM_TOOLS,
            description={
                "suggested_value": options.get(
                    CONF_CUSTOM_TOOLS, RECOMMENDED_CUSTOM_TOOLS
                )
            },
            default=options.get(CONF_CUSTOM_TOOLS, RECOMMENDED_CUSTOM_TOOLS),
        ): TextSelector(TextSelectorConfig(multiline=True)),
        vol.Optional(
            CONF_SEARCH_ALLOWED_DOMAINS,
            description={
                "suggested_value": options.get(
                    CONF_SEARCH_ALLOWED_DOMAINS, RECOMMENDED_SEARCH_ALLOWED_DOMAINS
                )
            },
            default=options.get(
                CONF_SEARCH_ALLOWED_DOMAINS, RECOMMENDED_SEARCH_ALLOWED_DOMAINS
            ),
        ): TextSelector(TextSelectorConfig(multiline=True)),
        vol.Optional(
            CONF_SEARCH_EXCLUDED_DOMAINS,
            description={
                "suggested_value": options.get(
                    CONF_SEARCH_EXCLUDED_DOMAINS, RECOMMENDED_SEARCH_EXCLUDED_DOMAINS
                )
            },
            default=options.get(
                CONF_SEARCH_EXCLUDED_DOMAINS, RECOMMENDED_SEARCH_EXCLUDED_DOMAINS
            ),
        ): TextSelector(TextSelectorConfig(multiline=True)),
        vol.Optional(
            CONF_SEARCH_ALLOWED_X_HANDLES,
            description={
                "suggested_value": options.get(
                    CONF_SEARCH_ALLOWED_X_HANDLES,
                    RECOMMENDED_SEARCH_ALLOWED_X_HANDLES,
                )
            },
            default=options.get(
                CONF_SEARCH_ALLOWED_X_HANDLES, RECOMMENDED_SEARCH_ALLOWED_X_HANDLES
            ),
        ): TextSelector(TextSelectorConfig(multiline=True)),
        vol.Optional(
            CONF_SEARCH_EXCLUDED_X_HANDLES,
            description={
                "suggested_value": options.get(
                    CONF_SEARCH_EXCLUDED_X_HANDLES,
                    RECOMMENDED_SEARCH_EXCLUDED_X_HANDLES,
                )
            },
            default=options.get(
                CONF_SEARCH_EXCLUDED_X_HANDLES, RECOMMENDED_SEARCH_EXCLUDED_X_HANDLES
            ),
        ): TextSelector(TextSelectorConfig(multiline=True)),
        vol.Optional(
            CONF_SEARCH_FROM_DATE,
            description={
                "suggested_value": options.get(
                    CONF_SEARCH_FROM_DATE, RECOMMENDED_SEARCH_FROM_DATE
                )
            },
            default=options.get(CONF_SEARCH_FROM_DATE, RECOMMENDED_SEARCH_FROM_DATE),
        ): TextSelector(TextSelectorConfig(type="text")),
        vol.Optional(
            CONF_SEARCH_TO_DATE,
            description={
                "suggested_value": options.get(
                    CONF_SEARCH_TO_DATE, RECOMMENDED_SEARCH_TO_DATE
                )
            },
            default=options.get(CONF_SEARCH_TO_DATE, RECOMMENDED_SEARCH_TO_DATE),
        ): TextSelector(TextSelectorConfig(type="text")),
        vol.Optional(
            CONF_SHOW_CITATIONS,
            description={
                "suggested_value": options.get(
                    CONF_SHOW_CITATIONS, RECOMMENDED_SHOW_CITATIONS
                )
            },
            default=options.get(CONF_SHOW_CITATIONS, RECOMMENDED_SHOW_CITATIONS),
        ): bool,
        vol.Optional(
            CONF_SEND_USER_NAME,
            description={
                "suggested_value": options.get(
                    CONF_SEND_USER_NAME, RECOMMENDED_SEND_USER_NAME
                )
            },
            default=options.get(CONF_SEND_USER_NAME, RECOMMENDED_SEND_USER_NAME),
        ): bool,
        vol.Optional(
            CONF_LOCATION_CONTEXT,
            description={
                "suggested_value": options.get(CONF_LOCATION_CONTEXT, "")
            },
            default=options.get(CONF_LOCATION_CONTEXT, ""),
        ): TextSelector(TextSelectorConfig(type="text")),
        vol.Optional(
            CONF_VOICE_OPTIMIZED,
            description={
                "suggested_value": options.get(
                    CONF_VOICE_OPTIMIZED, RECOMMENDED_VOICE_OPTIMIZED
                )
            },
            default=options.get(CONF_VOICE_OPTIMIZED, RECOMMENDED_VOICE_OPTIMIZED),
        ): bool,
        vol.Optional(
            CONF_HOME_CONTEXT,
            description={
                "suggested_value": options.get(
                    CONF_HOME_CONTEXT, RECOMMENDED_HOME_CONTEXT
                )
            },
            default=options.get(CONF_HOME_CONTEXT, RECOMMENDED_HOME_CONTEXT),
        ): bool,
        vol.Optional(
            CONF_AUTO_MODEL_ROUTING,
            description={
                "suggested_value": options.get(
                    CONF_AUTO_MODEL_ROUTING, RECOMMENDED_AUTO_MODEL_ROUTING
                )
            },
            default=options.get(
                CONF_AUTO_MODEL_ROUTING, RECOMMENDED_AUTO_MODEL_ROUTING
            ),
        ): bool,
        vol.Required(
            CONF_RECOMMENDED, default=options.get(CONF_RECOMMENDED, True)
        ): bool,
    }

    if include_voice:
        schema.update(parent_config_option_schema(options))

    # Advanced sampling params only when "Recommended model settings" is off
    if options.get(CONF_RECOMMENDED, True):
        return schema

    schema.update(
        {
            vol.Optional(
                CONF_MAX_TOKENS,
                description={"suggested_value": options.get(CONF_MAX_TOKENS)},
                default=options.get(CONF_MAX_TOKENS, RECOMMENDED_MAX_TOKENS),
            ): int,
            vol.Optional(
                CONF_TOP_P,
                description={"suggested_value": options.get(CONF_TOP_P)},
                default=options.get(CONF_TOP_P, RECOMMENDED_TOP_P),
            ): NumberSelector(NumberSelectorConfig(min=0, max=1, step=0.05)),
            vol.Optional(
                CONF_TEMPERATURE,
                description={"suggested_value": options.get(CONF_TEMPERATURE)},
                default=options.get(CONF_TEMPERATURE, RECOMMENDED_TEMPERATURE),
            ): NumberSelector(NumberSelectorConfig(min=0, max=2, step=0.05)),
            vol.Optional(
                CONF_REASONING_EFFORT,
                description={"suggested_value": options.get(CONF_REASONING_EFFORT)},
                default=options.get(
                    CONF_REASONING_EFFORT, RECOMMENDED_REASONING_EFFORT
                ),
            ): SelectSelector(
                SelectSelectorConfig(
                    options=[
                        SelectOptionDict(
                            value="none", label="Provider default (not sent)"
                        ),
                        SelectOptionDict(value="low", label="Low"),
                        SelectOptionDict(value="medium", label="Medium"),
                        SelectOptionDict(value="high", label="High"),
                    ],
                    mode=SelectSelectorMode.DROPDOWN,
                )
            ),
        }
    )
    return schema


class GrokConversationSubentryFlowHandler(ConfigSubentryFlow):
    """Flow for managing Grok conversation (Assist) subentries."""

    options: dict[str, Any]
    _chat_models: list[str] | None = None
    last_rendered_recommended: bool = True

    @property
    def _is_new(self) -> bool:
        """Return if this is a new subentry."""
        return self.source == "user"

    async def _async_get_chat_models(self) -> list[str]:
        """List chat models from xAI (cached per subentry flow session)."""
        if self._chat_models is not None:
            return self._chat_models

        entry = self._get_entry()
        api_key = entry.data.get(CONF_API_KEY, "")
        client = openai.AsyncOpenAI(
            api_key=api_key,
            base_url="https://api.x.ai/v1",
            http_client=cast(Any, get_async_client(self.hass)),
        )
        models = await async_list_chat_models(client)
        models = [m for m in models if m not in RETIRED_MODELS]

        for key, default in (
            (CONF_CHAT_MODEL, RECOMMENDED_CHAT_MODEL),
            (CONF_FAST_MODEL, RECOMMENDED_FAST_MODEL),
            (CONF_FALLBACK_MODEL, RECOMMENDED_FALLBACK_MODEL),
            (CONF_VISION_MODEL, RECOMMENDED_VISION_MODEL),
        ):
            current = effective_model_choice(self.options.get(key), default)
            if (
                isinstance(current, str)
                and current
                and current not in models
                and is_chat_model_id(current)
            ):
                models = [current, *models]

        self._chat_models = models
        return models

    async def async_step_user(
        self, user_input: dict[str, Any] | None = None
    ) -> SubentryFlowResult:
        """Add a conversation subentry."""
        self.options = dict(RECOMMENDED_CONVERSATION_OPTIONS)
        self.last_rendered_recommended = self.options.get(CONF_RECOMMENDED, True)
        return await self.async_step_init()

    async def async_step_reconfigure(
        self, user_input: dict[str, Any] | None = None
    ) -> SubentryFlowResult:
        """Handle reconfiguration of a conversation subentry."""
        self.options = dict(self._get_reconfigure_subentry().data)
        self.last_rendered_recommended = self.options.get(CONF_RECOMMENDED, True)
        return await self.async_step_init()

    async def async_step_init(
        self, user_input: dict[str, Any] | None = None
    ) -> SubentryFlowResult:
        """Manage conversation subentry options."""
        from homeassistant.config_entries import ConfigEntryState

        if self._get_entry().state is not ConfigEntryState.LOADED:
            return self.async_abort(reason="entry_not_loaded")

        options = self.options
        errors: dict[str, str] = {}
        chat_models = await self._async_get_chat_models()

        if user_input is not None:
            if user_input[CONF_RECOMMENDED] == self.last_rendered_recommended:
                resolved = _resolve_llm_hass_api(
                    self.hass, user_input.get(CONF_LLM_HASS_API), errors
                )
                if CONF_LLM_HASS_API in errors:
                    pass
                elif resolved is None:
                    user_input.pop(CONF_LLM_HASS_API, None)
                else:
                    user_input[CONF_LLM_HASS_API] = resolved

                _validate_conversation_models(user_input, errors)

                if not errors:
                    name = user_input.pop(CONF_NAME, None)
                    # Drop voice/budget keys if a legacy form somehow included them.
                    data = {
                        key: value
                        for key, value in user_input.items()
                        if key in CONVERSATION_OPTION_KEYS or key == CONF_LLM_HASS_API
                    }
                    if self._is_new:
                        return self.async_create_entry(
                            title=name or DEFAULT_CONVERSATION_NAME,
                            data=data,
                        )
                    return self.async_update_and_abort(
                        self._get_entry(),
                        self._get_reconfigure_subentry(),
                        data=data,
                    )
            else:
                self.last_rendered_recommended = user_input[CONF_RECOMMENDED]
                options = {
                    **dict(options),
                    **user_input,
                    CONF_RECOMMENDED: user_input[CONF_RECOMMENDED],
                }
                self.options = options

        schema = openai_config_option_schema(
            self.hass, options, chat_models=chat_models, include_voice=False
        )
        if self._is_new:
            schema = {
                vol.Required(CONF_NAME, default=DEFAULT_CONVERSATION_NAME): str,
                **schema,
            }
        return self.async_show_form(
            step_id="init",
            data_schema=vol.Schema(schema),
            errors=errors,
        )


class GrokAITaskSubentryFlowHandler(ConfigSubentryFlow):
    """Flow for managing Grok AI Task subentries."""

    options: dict[str, Any]
    _chat_models: list[str] | None = None
    last_rendered_recommended: bool = True

    @property
    def _is_new(self) -> bool:
        """Return if this is a new subentry."""
        return self.source == "user"

    async def _async_get_chat_models(self) -> list[str]:
        """List chat models from xAI (cached per subentry flow session)."""
        if self._chat_models is not None:
            return self._chat_models

        entry = self._get_entry()
        api_key = entry.data.get(CONF_API_KEY, "")
        client = openai.AsyncOpenAI(
            api_key=api_key,
            base_url="https://api.x.ai/v1",
            # Legacy HTTPX clients are supported at runtime only (openai 3.x / HTTPX2).
            http_client=cast(Any, get_async_client(self.hass)),
        )
        models = await async_list_chat_models(client)
        models = [m for m in models if m not in RETIRED_MODELS]

        current = effective_model_choice(
            self.options.get(CONF_CHAT_MODEL), RECOMMENDED_CHAT_MODEL
        )
        if (
            isinstance(current, str)
            and current
            and current not in models
            and is_chat_model_id(current)
        ):
            models = [current, *models]

        self._chat_models = models
        return models

    async def async_step_user(
        self, user_input: dict[str, Any] | None = None
    ) -> SubentryFlowResult:
        """Add a subentry."""
        self.options = dict(RECOMMENDED_AI_TASK_OPTIONS)
        self.last_rendered_recommended = self.options.get(CONF_RECOMMENDED, True)
        return await self.async_step_init()

    async def async_step_reconfigure(
        self, user_input: dict[str, Any] | None = None
    ) -> SubentryFlowResult:
        """Handle reconfiguration of a subentry."""
        self.options = dict(self._get_reconfigure_subentry().data)
        self.last_rendered_recommended = self.options.get(CONF_RECOMMENDED, True)
        return await self.async_step_init()

    async def async_step_init(
        self, user_input: dict[str, Any] | None = None
    ) -> SubentryFlowResult:
        """Manage AI Task subentry options."""
        from homeassistant.config_entries import ConfigEntryState

        if self._get_entry().state is not ConfigEntryState.LOADED:
            return self.async_abort(reason="entry_not_loaded")

        options = self.options
        errors: dict[str, str] = {}
        chat_models = await self._async_get_chat_models()

        if user_input is not None:
            if user_input[CONF_RECOMMENDED] == self.last_rendered_recommended:
                model_val = user_input.get(CONF_CHAT_MODEL)
                if model_val and model_val in RETIRED_CHAT_MODELS:
                    errors[CONF_CHAT_MODEL] = "model_retired"
                elif model_val and (
                    model_val in UNSUPPORTED_MODELS
                    or not is_chat_model_id(str(model_val))
                ):
                    errors[CONF_CHAT_MODEL] = "model_not_supported"

                if not errors:
                    name = user_input.pop(CONF_NAME, None)
                    data = {
                        CONF_RECOMMENDED: user_input.get(CONF_RECOMMENDED, True),
                        CONF_CHAT_MODEL: user_input.get(
                            CONF_CHAT_MODEL, RECOMMENDED_CHAT_MODEL
                        ),
                        CONF_IMAGE_MODEL: user_input.get(
                            CONF_IMAGE_MODEL, RECOMMENDED_IMAGE_GENERATION_MODEL
                        ),
                        # Always persist AI Task max_tokens so structured
                        # replies aren't truncated under the Assist default.
                        CONF_MAX_TOKENS: user_input.get(
                            CONF_MAX_TOKENS, RECOMMENDED_AI_TASK_MAX_TOKENS
                        )
                        if not user_input.get(CONF_RECOMMENDED, True)
                        else RECOMMENDED_AI_TASK_MAX_TOKENS,
                    }
                    if not data[CONF_RECOMMENDED]:
                        if CONF_TEMPERATURE in user_input:
                            data[CONF_TEMPERATURE] = user_input[CONF_TEMPERATURE]

                    if self._is_new:
                        return self.async_create_entry(
                            title=name or DEFAULT_AI_TASK_NAME,
                            data=data,
                        )
                    return self.async_update_and_abort(
                        self._get_entry(),
                        self._get_reconfigure_subentry(),
                        data=data,
                    )
            else:
                self.last_rendered_recommended = user_input[CONF_RECOMMENDED]
                options = {
                    **dict(options),
                    **user_input,
                    CONF_RECOMMENDED: user_input[CONF_RECOMMENDED],
                }
                self.options = options

        schema = self._build_schema(
            options, chat_models, include_name=self._is_new
        )
        return self.async_show_form(
            step_id="init",
            data_schema=vol.Schema(schema),
            errors=errors,
        )

    def _build_schema(
        self,
        options: dict[str, Any],
        chat_models: list[str],
        *,
        include_name: bool,
    ) -> VolDictType:
        """Build the AI Task subentry form schema."""
        step_schema: VolDictType = {}
        if include_name:
            step_schema[
                vol.Required(CONF_NAME, default=DEFAULT_AI_TASK_NAME)
            ] = str

        chat_default = options.get(CONF_CHAT_MODEL, RECOMMENDED_CHAT_MODEL)
        image_default = options.get(
            CONF_IMAGE_MODEL, RECOMMENDED_IMAGE_GENERATION_MODEL
        )

        step_schema.update(
            {
                vol.Optional(
                    CONF_CHAT_MODEL,
                    description={"suggested_value": chat_default},
                    default=chat_default,
                ): _model_select(
                    chat_models, chat_default, RECOMMENDED_CHAT_MODEL
                ),
                vol.Optional(
                    CONF_IMAGE_MODEL,
                    description={"suggested_value": image_default},
                    default=image_default,
                ): TextSelector(TextSelectorConfig(type="text")),
                vol.Required(
                    CONF_RECOMMENDED,
                    default=options.get(CONF_RECOMMENDED, True),
                ): bool,
            }
        )

        if not options.get(CONF_RECOMMENDED, True):
            step_schema.update(
                {
                    vol.Optional(
                        CONF_MAX_TOKENS,
                        description={
                            "suggested_value": options.get(CONF_MAX_TOKENS)
                        },
                        default=options.get(
                            CONF_MAX_TOKENS, RECOMMENDED_AI_TASK_MAX_TOKENS
                        ),
                    ): int,
                    vol.Optional(
                        CONF_TEMPERATURE,
                        description={
                            "suggested_value": options.get(CONF_TEMPERATURE)
                        },
                        default=options.get(
                            CONF_TEMPERATURE, RECOMMENDED_TEMPERATURE
                        ),
                    ): NumberSelector(
                        NumberSelectorConfig(min=0, max=2, step=0.05)
                    ),
                }
            )
        return step_schema
