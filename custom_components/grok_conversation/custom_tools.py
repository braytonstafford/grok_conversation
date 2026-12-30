"""Opt-in custom YAML tools for conversation subentries.

Users define tools in a multiline YAML option. Each tool has a name,
description, JSON Schema ``parameters``, and an ``action`` that is either:

* ``service`` / ``script`` — call an allowlisted Home Assistant service with
  templated ``data`` / ``target``
* ``template`` — evaluate a Jinja ``value_template`` with the tool args
  (``limited=True``: no state-machine / hass access)

No arbitrary code. Template and service failures become tool errors for the
model. Entity targets (including area/device/label/floor expansions) must be
exposed to Assist; targeting ``all`` is rejected.
"""

from __future__ import annotations

import copy
import math
import re
from dataclasses import dataclass
from typing import Any

import voluptuous as vol
import yaml

from homeassistant.components.homeassistant.exposed_entities import (
    async_should_expose,
)
from homeassistant.const import (
    ATTR_AREA_ID,
    ATTR_DEVICE_ID,
    ATTR_ENTITY_ID,
    ATTR_FLOOR_ID,
    ATTR_LABEL_ID,
    CONF_EXCLUDE,
    ENTITY_MATCH_ALL,
)
from homeassistant.core import HomeAssistant, callback
from homeassistant.exceptions import (
    HomeAssistantError,
    ServiceValidationError,
    TemplateError,
)
from homeassistant.helpers import entity_registry as er
from homeassistant.helpers import group as group_helper
from homeassistant.helpers import llm
from homeassistant.helpers.entity import entity_sources
from homeassistant.helpers.target import (
    TargetSelection,
    async_extract_referenced_entity_ids,
)
from homeassistant.helpers.template import Template

from .const import DOMAIN, LOGGER
from .log_privacy import exception_log_meta

try:
    import probatio
except ImportError:  # pragma: no cover - HA < 2026.8
    probatio = None  # type: ignore[assignment]

ToolResult = getattr(llm, "ToolResult", None)

# Soft caps so a bad paste cannot blow up options / the model prompt.
CUSTOM_TOOLS_MAX_BYTES = 32_768
CUSTOM_TOOLS_MAX_COUNT = 32
CUSTOM_TOOLS_MAX_DESCRIPTION = 1024  # 1 KB
CUSTOM_TOOLS_MAX_NAME = 64
CUSTOM_TOOLS_MAX_SCHEMA_BYTES = 16_384
_TOOL_NAME_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9_]{0,63}$")
_SERVICE_ID_RE = re.compile(r"^[a-z0-9_]+$")

# Conservative allowlist of domains that custom service/script actions may call.
# ``script`` is further limited to exposed ``script.<object_id>`` entities.
# ``scene`` additionally requires every entity in the scene's ``entity_id``
# attribute to be Assist-exposed (activating a scene can otherwise turn on
# unexposed members).
_ALLOWED_SERVICE_DOMAINS = frozenset(
    {
        "light",
        "switch",
        "fan",
        "cover",
        "climate",
        "media_player",
        "scene",
        "input_boolean",
        "input_button",
        "input_number",
        "input_select",
        "input_text",
        "input_datetime",
        "counter",
        "timer",
        "vacuum",
        "lock",
        "number",
        "select",
        "button",
        "humidifier",
        "water_heater",
        "valve",
        "siren",
        "script",
    }
)

# Built-in Assist / LLM / xAI tool names (matched case-insensitively).
_RESERVED_TOOL_NAMES_LOWER = frozenset(
    n.lower()
    for n in (
        "HassTurnOn",
        "HassTurnOff",
        "HassToggle",
        "HassCancelAllTimers",
        "HassStartTimer",
        "HassCancelTimer",
        "HassIncreaseTimer",
        "HassDecreaseTimer",
        "HassPauseTimer",
        "HassUnpauseTimer",
        "HassLightSet",
        "HassClimateSetTemperature",
        "HassMediaSearchAndPlay",
        "HassMediaPause",
        "HassMediaUnpause",
        "HassMediaNext",
        "HassMediaPrevious",
        "HassSetVolume",
        "HassListAddItem",
        "HassListCompleteItem",
        "GetDateTime",
        "GetLiveContext",
        # xAI / integration server tools
        "web_search",
        "x_search",
        "code_interpreter",
    )
)

_ALLOWED_JSON_TYPES = frozenset(
    {"string", "integer", "number", "boolean", "object", "array", "null"}
)
_PARAM_ROOT_KEYS = frozenset(
    {
        "type",
        "properties",
        "required",
        "additionalProperties",
        "description",
        "title",
        "$schema",
    }
)
_PROP_KEYS = frozenset(
    {
        "type",
        "description",
        "title",
        "enum",
        "default",
        "minimum",
        "maximum",
        "exclusiveMinimum",
        "exclusiveMaximum",
        "minLength",
        "maxLength",
        "pattern",
        "format",
        "items",
        "properties",
        "required",
        "additionalProperties",
        "minItems",
        "maxItems",
    }
)
_TARGET_KEYS = (
    ATTR_ENTITY_ID,
    ATTR_DEVICE_ID,
    ATTR_AREA_ID,
    ATTR_FLOOR_ID,
    ATTR_LABEL_ID,
)
_TARGET_KEY_SET = frozenset(_TARGET_KEYS)

ACTION_SERVICE = "service"
ACTION_SCRIPT = "script"
ACTION_TEMPLATE = "template"
_ALLOWED_ACTIONS = frozenset({ACTION_SERVICE, ACTION_SCRIPT, ACTION_TEMPLATE})
# Service/script actions can control devices; template actions are read-only.
_DEVICE_CONTROLLING_ACTIONS = frozenset({ACTION_SERVICE, ACTION_SCRIPT})

_TYPE_MAP = {
    "string": str,
    "integer": int,
    "number": (int, float),
    "boolean": bool,
    "object": dict,
    "array": list,
}
_NUMERIC_CONSTRAINT_KEYS = frozenset(
    {"minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum"}
)
_STRING_CONSTRAINT_KEYS = frozenset({"minLength", "maxLength", "pattern"})
_ARRAY_CONSTRAINT_KEYS = frozenset({"minItems", "maxItems", "items"})
_OBJECT_CONSTRAINT_KEYS = frozenset(
    {"properties", "required", "additionalProperties"}
)


class CustomToolsValidationError(ValueError):
    """Raised when custom tools YAML fails validation."""

    def __init__(self, message: str, *, error_key: str = "custom_tools_invalid") -> None:
        super().__init__(message)
        self.error_key = error_key
        self.message = message


@dataclass(frozen=True)
class CustomToolDefinition:
    """Parsed custom tool definition (serializable; no compiled templates)."""

    name: str
    description: str
    parameters: dict[str, Any]
    action: dict[str, Any]


def _empty_parameters_schema() -> Any:
    """Return an empty schema compatible with the running HA version."""
    if probatio is not None:
        return probatio.Schema({})
    return vol.Schema({})


def _is_reserved_tool_name(name: str) -> bool:
    """True when ``name`` collides with a built-in Assist / search / CI tool.

    Matching is case-insensitive. Also rejects ``Hass*`` and ``intent__*``.
    """
    lower = name.lower()
    if lower in _RESERVED_TOOL_NAMES_LOWER:
        return True
    if lower.startswith("hass"):
        return True
    if lower.startswith(
        ("intent__", "script__", "llm__", "todo__", "calendar__")
    ):
        return True
    return False


def _validate_schema_node(
    prefix: str, name: str, path: str, schema: dict[str, Any], *, root: bool
) -> None:
    """Recursively validate a JSON Schema node used for tool parameters."""
    allowed = _PARAM_ROOT_KEYS if root else _PROP_KEYS
    unknown = set(schema) - allowed
    if unknown:
        raise CustomToolsValidationError(
            f"{prefix} ('{name}'): unsupported keys on {path}: "
            f"{', '.join(sorted(unknown))}."
        )
    prop_type = schema.get("type")
    if prop_type is not None and prop_type not in _ALLOWED_JSON_TYPES:
        raise CustomToolsValidationError(
            f"{prefix} ('{name}'): {path} has invalid type {prop_type!r}."
        )
    if "enum" in schema and not isinstance(schema["enum"], list):
        raise CustomToolsValidationError(
            f"{prefix} ('{name}'): {path} enum must be a list."
        )
    if "pattern" in schema:
        pattern = schema["pattern"]
        if not isinstance(pattern, str):
            raise CustomToolsValidationError(
                f"{prefix} ('{name}'): {path} pattern must be a string."
            )
        try:
            re.compile(pattern)
        except re.error as err:
            raise CustomToolsValidationError(
                f"{prefix} ('{name}'): {path} pattern is not a valid regex: {err}."
            ) from err
    additional = schema.get("additionalProperties", True)
    if additional not in (True, False):
        # Schema-valued additionalProperties is not supported (keep validation simple).
        raise CustomToolsValidationError(
            f"{prefix} ('{name}'): {path} additionalProperties must be a boolean."
        )
    properties = schema.get("properties")
    if properties is not None:
        if not isinstance(properties, dict):
            raise CustomToolsValidationError(
                f"{prefix} ('{name}'): {path} properties must be a mapping."
            )
        for prop_name, prop_schema in properties.items():
            if not isinstance(prop_name, str) or not prop_name:
                raise CustomToolsValidationError(
                    f"{prefix} ('{name}'): property names under {path} must be "
                    "non-empty strings."
                )
            if not isinstance(prop_schema, dict):
                raise CustomToolsValidationError(
                    f"{prefix} ('{name}'): {path}.{prop_name} must be a mapping."
                )
            _validate_schema_node(
                prefix, name, f"{path}.{prop_name}", prop_schema, root=False
            )
    required = schema.get("required")
    if required is not None:
        if not isinstance(required, list) or not all(
            isinstance(item, str) for item in required
        ):
            raise CustomToolsValidationError(
                f"{prefix} ('{name}'): {path} required must be a list of strings."
            )
        props = properties if isinstance(properties, dict) else {}
        missing = [item for item in required if item not in props]
        if missing:
            raise CustomToolsValidationError(
                f"{prefix} ('{name}'): {path} required lists unknown properties: "
                f"{', '.join(missing)}."
            )
    items = schema.get("items")
    if items is not None:
        if not isinstance(items, dict):
            raise CustomToolsValidationError(
                f"{prefix} ('{name}'): {path} items must be a mapping."
            )
        _validate_schema_node(prefix, name, f"{path}.items", items, root=False)


def _validate_parameters_schema(
    prefix: str, name: str, parameters: dict[str, Any]
) -> dict[str, Any]:
    """Validate and normalize a JSON Schema object for tool parameters."""
    raw_size = len(
        yaml.safe_dump(parameters, default_flow_style=False, allow_unicode=True).encode(
            "utf-8"
        )
    )
    if raw_size > CUSTOM_TOOLS_MAX_SCHEMA_BYTES:
        raise CustomToolsValidationError(
            f"{prefix} ('{name}'): parameters schema exceeds "
            f"{CUSTOM_TOOLS_MAX_SCHEMA_BYTES} bytes.",
        )
    if parameters.get("type", "object") != "object":
        raise CustomToolsValidationError(
            f"{prefix} ('{name}'): parameters.type must be 'object'.",
        )
    params = copy.deepcopy(parameters)
    params.setdefault("type", "object")
    params.setdefault("properties", {})
    _validate_schema_node(prefix, name, "parameters", params, root=True)
    return params


def parse_custom_tools_yaml(raw: str | None) -> list[CustomToolDefinition]:
    """Parse and validate custom tools YAML text.

    Empty / whitespace → no tools. Raises ``CustomToolsValidationError`` with
    a clear message on failure.
    """
    text = (raw or "").strip()
    if not text:
        return []
    if len(text.encode("utf-8")) > CUSTOM_TOOLS_MAX_BYTES:
        raise CustomToolsValidationError(
            f"Custom tools YAML exceeds {CUSTOM_TOOLS_MAX_BYTES} bytes.",
            error_key="custom_tools_too_large",
        )
    try:
        loaded = yaml.safe_load(text)
    except yaml.YAMLError as err:
        raise CustomToolsValidationError(
            f"Invalid YAML: {err}",
            error_key="custom_tools_yaml",
        ) from err

    if loaded is None:
        return []
    if isinstance(loaded, dict) and "tools" in loaded:
        loaded = loaded["tools"]
    if not isinstance(loaded, list):
        raise CustomToolsValidationError(
            "Custom tools YAML must be a list of tools "
            "(or a mapping with a 'tools' list).",
        )
    if len(loaded) > CUSTOM_TOOLS_MAX_COUNT:
        raise CustomToolsValidationError(
            f"At most {CUSTOM_TOOLS_MAX_COUNT} custom tools are allowed.",
            error_key="custom_tools_too_many",
        )

    seen: set[str] = set()
    seen_lower: set[str] = set()
    result: list[CustomToolDefinition] = []
    for index, item in enumerate(loaded):
        prefix = f"Tool #{index + 1}"
        if not isinstance(item, dict):
            raise CustomToolsValidationError(f"{prefix} must be a mapping.")
        name = item.get("name")
        if not isinstance(name, str) or not _TOOL_NAME_RE.match(name):
            raise CustomToolsValidationError(
                f"{prefix}: 'name' must match {_TOOL_NAME_RE.pattern} "
                "(letter first, then letters/digits/underscore, max 64).",
            )
        if len(name) > CUSTOM_TOOLS_MAX_NAME:
            raise CustomToolsValidationError(
                f"{prefix}: name exceeds {CUSTOM_TOOLS_MAX_NAME} characters.",
            )
        if _is_reserved_tool_name(name):
            raise CustomToolsValidationError(
                f"{prefix}: name '{name}' is reserved for built-in Assist / "
                "search / code tools.",
                error_key="custom_tools_reserved_name",
            )
        if name in seen or name.lower() in seen_lower:
            raise CustomToolsValidationError(
                f"Duplicate custom tool name '{name}'.",
            )
        seen.add(name)
        seen_lower.add(name.lower())
        description = item.get("description")
        if not isinstance(description, str) or not description.strip():
            raise CustomToolsValidationError(
                f"{prefix} ('{name}'): 'description' must be a non-empty string.",
            )
        if len(description) > CUSTOM_TOOLS_MAX_DESCRIPTION:
            raise CustomToolsValidationError(
                f"{prefix} ('{name}'): description exceeds "
                f"{CUSTOM_TOOLS_MAX_DESCRIPTION} characters.",
            )
        parameters = item.get("parameters")
        if not isinstance(parameters, dict):
            raise CustomToolsValidationError(
                f"{prefix} ('{name}'): 'parameters' must be a JSON Schema object.",
            )
        params = _validate_parameters_schema(prefix, name, parameters)

        action = item.get("action")
        if not isinstance(action, dict):
            raise CustomToolsValidationError(
                f"{prefix} ('{name}'): 'action' must be a mapping.",
            )
        action_type = action.get("type")
        if action_type not in _ALLOWED_ACTIONS:
            raise CustomToolsValidationError(
                f"{prefix} ('{name}'): action.type must be one of "
                f"{sorted(_ALLOWED_ACTIONS)} (got {action_type!r}).",
            )
        _validate_action(prefix, name, action_type, action)
        result.append(
            CustomToolDefinition(
                name=name,
                description=description.strip(),
                parameters=params,
                action=copy.deepcopy(action),
            )
        )
    return result


def _normalize_service_parts(
    domain: str | None, service: str | None
) -> tuple[str | None, str | None]:
    """Lowercase + strip domain/service; reject non [a-z0-9_] identifiers."""
    if domain is None or service is None:
        return None, None
    if not isinstance(domain, str) or not isinstance(service, str):
        return None, None
    domain_n = domain.strip().lower()
    service_n = service.strip().lower()
    if not _SERVICE_ID_RE.match(domain_n) or not _SERVICE_ID_RE.match(service_n):
        return None, None
    return domain_n, service_n


def _is_allowed_service(domain: str, service: str) -> bool:
    """True when domain is on the conservative allowlist."""
    if domain not in _ALLOWED_SERVICE_DOMAINS:
        return False
    # script.reload is never allowed even though script domain is.
    if domain == "script" and service == "reload":
        return False
    return True


def _validate_action(
    prefix: str, name: str, action_type: str, action: dict[str, Any]
) -> None:
    """Validate action fields without compiling templates against hass."""
    if action_type == ACTION_TEMPLATE:
        value = action.get("value_template")
        if not isinstance(value, str) or not value.strip():
            raise CustomToolsValidationError(
                f"{prefix} ('{name}'): template action requires "
                "'value_template' string.",
            )
        return

    domain, service = _resolve_service(action, action_type)
    if domain is None or service is None:
        raise CustomToolsValidationError(
            f"{prefix} ('{name}'): {action_type} action requires "
            "'service' as 'domain.service', or 'domain'+'service' "
            "(script actions may use 'script: script.my_script'). "
            "Domain and service must be lowercase [a-z0-9_] identifiers.",
        )
    if not _is_allowed_service(domain, service):
        raise CustomToolsValidationError(
            f"{prefix} ('{name}'): service '{domain}.{service}' is not "
            "on the custom-tools allowlist.",
            error_key="custom_tools_blocked_service",
        )
    # ``data.exclude`` is only a passthrough for named scripts; elsewhere users
    # must use ``target.exclude``.
    if (
        domain != "script"
        and isinstance(action.get("data"), dict)
        and CONF_EXCLUDE in action["data"]
    ):
        raise CustomToolsValidationError(
            f"{prefix} ('{name}'): data.exclude is only allowed for script "
            "actions; put exclusions under target.exclude.",
        )
    for key in ("data", "target"):
        if key in action and action[key] is not None and not isinstance(
            action[key], (dict, list, str)
        ):
            raise CustomToolsValidationError(
                f"{prefix} ('{name}'): action.{key} must be a mapping, "
                "list, or template string.",
            )
        if isinstance(action.get(key), dict):
            # Only ``target.exclude`` is a selector; ``data.exclude`` may be a
            # named-script field and must not be schema-checked as a target.
            _reject_match_all_in_mapping(
                prefix,
                name,
                action[key],
                validate_exclude=(key == "target"),
            )


def _validate_exclude_mapping(
    prefix: str, name: str, exclude: Any, *, config_time: bool
) -> dict[str, Any]:
    """Validate an exclude block; reject null/empty/unknown keys."""
    if config_time:
        def _raise(message: str, err: Exception | None = None) -> None:
            if err is not None:
                raise CustomToolsValidationError(
                    f"{prefix} ('{name}'): {message}"
                ) from err
            raise CustomToolsValidationError(f"{prefix} ('{name}'): {message}")
    else:
        def _raise(message: str, err: Exception | None = None) -> None:
            if err is not None:
                raise HomeAssistantError(message) from err
            raise HomeAssistantError(message)

    if exclude is None or not isinstance(exclude, dict):
        _raise("exclude must be a non-empty mapping.")
    assert isinstance(exclude, dict)
    if not exclude:
        _raise("exclude must include at least one selector.")
    if CONF_EXCLUDE in exclude:
        _raise("nested exclude blocks are not allowed.")
    unknown = set(exclude) - _TARGET_KEY_SET
    if unknown:
        _raise(
            "unsupported exclude keys: "
            + ", ".join(sorted(str(k) for k in unknown))
            + "."
        )
    for key in _TARGET_KEYS:
        if key not in exclude:
            continue
        value = exclude[key]
        if value is None or value == "" or value == []:
            _raise(
                f"exclude.{key} must be a non-empty selector "
                "(null, empty string, and [] are not allowed)."
            )
        if isinstance(value, list) and not value:
            _raise(f"exclude.{key} must be a non-empty selector.")
        if isinstance(value, list):
            for item in value:
                if not isinstance(item, str) or not item.strip():
                    _raise(
                        f"exclude.{key} entries must be non-empty strings."
                    )
                if "," in item:
                    _raise(
                        f"exclude.{key} entries must be single ids "
                        "(comma-separated values are not allowed)."
                    )
        elif isinstance(value, str):
            if not value.strip():
                _raise(
                    f"exclude.{key} must be a non-empty selector "
                    "(null, empty string, and [] are not allowed)."
                )
            if "," in value:
                _raise(
                    f"exclude.{key} must be a single id "
                    "(comma-separated values are not allowed)."
                )
        else:
            _raise(f"exclude.{key} must be a string or list of strings.")
        try:
            _reject_match_all(value)
        except HomeAssistantError as err:
            _raise(str(err), err)
    return exclude


def _reject_match_all_in_mapping(
    prefix: str,
    name: str,
    mapping: dict[str, Any],
    *,
    validate_exclude: bool = True,
) -> None:
    """Reject ENTITY_MATCH_ALL / 'all' in target-like mappings at config time."""
    for key in _TARGET_KEYS:
        if key not in mapping:
            continue
        try:
            _reject_match_all(mapping[key])
        except HomeAssistantError as err:
            raise CustomToolsValidationError(
                f"{prefix} ('{name}'): {err}",
            ) from err
    if validate_exclude and CONF_EXCLUDE in mapping:
        _validate_exclude_mapping(
            prefix, name, mapping[CONF_EXCLUDE], config_time=True
        )


def _resolve_service(
    action: dict[str, Any], action_type: str
) -> tuple[str | None, str | None]:
    """Return normalized (domain, service) for a service/script action."""
    if action_type == ACTION_SCRIPT:
        script_ref = action.get("script") or action.get("entity_id")
        if isinstance(script_ref, str) and script_ref.strip():
            script_id = script_ref.strip()
            if "." in script_id:
                domain, object_id = script_id.split(".", 1)
                if domain.strip().lower() == "script":
                    return _normalize_service_parts("script", object_id)
            else:
                return _normalize_service_parts("script", script_id)

    service = action.get("service")
    if isinstance(service, str) and "." in service:
        domain, svc = service.split(".", 1)
        return _normalize_service_parts(domain, svc)
    domain = action.get("domain")
    if isinstance(domain, str) and isinstance(service, str) and "." not in service:
        return _normalize_service_parts(domain, service)
    return None, None


def validate_custom_tools_option(raw: str | None) -> str | None:
    """Validate option text; return an error key or None when valid."""
    try:
        parse_custom_tools_yaml(raw)
    except CustomToolsValidationError as err:
        LOGGER.debug("Custom tools validation failed: %s", err.message)
        return err.error_key
    return None


def _render_templates(value: Any, hass: HomeAssistant, variables: dict[str, Any]) -> Any:
    """Recursively render string templates with ``limited=True`` (no hass/states)."""
    if isinstance(value, Template):
        return value.async_render(variables, parse_result=True, limited=True)
    if isinstance(value, str):
        if "{{" in value or "{%" in value:
            return Template(value, hass).async_render(
                variables, parse_result=True, limited=True
            )
        return value
    if isinstance(value, dict):
        return {
            key: _render_templates(item, hass, variables)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [_render_templates(item, hass, variables) for item in value]
    return value


def _reject_match_all(value: Any) -> None:
    """Reject HA's ENTITY_MATCH_ALL ('all') in any casing."""
    if isinstance(value, str) and value.strip().lower() == ENTITY_MATCH_ALL:
        raise HomeAssistantError(
            "Targeting 'all' entities is not allowed for custom tools."
        )
    if isinstance(value, list):
        for item in value:
            _reject_match_all(item)


def _as_selector_list(value: Any) -> list[Any]:
    """Normalize a target selector value to a list."""
    if value is None:
        return []
    if isinstance(value, list):
        return list(value)
    return [value]


def _combine_selector_values(existing: Any, new: Any) -> Any:
    """Union selector values from target and data (never silently overwrite)."""
    combined: list[Any] = []
    seen: set[Any] = set()
    for item in _as_selector_list(existing) + _as_selector_list(new):
        marker: Any
        try:
            marker = item
            if marker in seen:
                continue
            seen.add(marker)
        except TypeError:
            # Unhashable values — keep all (rare for HA target ids).
            pass
        combined.append(item)
    if len(combined) == 1:
        return combined[0]
    return combined


def _normalize_entity_id(entity_id: str) -> str:
    """Canonical entity id for comparisons (strip + lowercase)."""
    return entity_id.strip().lower()


def _normalize_entity_id_set(entity_ids: set[str] | list[str]) -> set[str]:
    """Normalize a collection of entity ids, dropping blanks."""
    result: set[str] = set()
    for entity_id in entity_ids:
        if not isinstance(entity_id, str):
            continue
        normalized = _normalize_entity_id(entity_id)
        if normalized:
            result.add(normalized)
    return result


def _normalize_selector_entity_ids(mapping: dict[str, Any]) -> dict[str, Any]:
    """Strip/lowercase entity_id values in a selector mapping."""
    if ATTR_ENTITY_ID not in mapping:
        return mapping
    normalized = copy.deepcopy(mapping)
    ids = [
        _normalize_entity_id(item) if isinstance(item, str) else item
        for item in _as_selector_list(normalized[ATTR_ENTITY_ID])
    ]
    ids = [item for item in ids if item]
    if len(ids) == 1:
        normalized[ATTR_ENTITY_ID] = ids[0]
    else:
        normalized[ATTR_ENTITY_ID] = ids
    return normalized


def _merge_target_selectors(
    target: dict[str, Any] | None,
    data: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Collect selectors from target and data; exclude comes from target only.

    Matching selector keys from target and data are combined (union), never
    silently overwritten. ``data.exclude`` is intentionally ignored so named
    scripts can still use an ``exclude`` field in service data.
    """
    combined: dict[str, Any] = {}
    for source in (target, data):
        if not isinstance(source, dict):
            continue
        for key in _TARGET_KEYS:
            if key not in source:
                continue
            _reject_match_all(source[key])
            if key in combined:
                combined[key] = _combine_selector_values(combined[key], source[key])
            else:
                combined[key] = source[key]

    if isinstance(target, dict) and CONF_EXCLUDE in target:
        exclude_val = _validate_exclude_mapping(
            "action", "runtime", target[CONF_EXCLUDE], config_time=False
        )
        combined[CONF_EXCLUDE] = copy.deepcopy(exclude_val)
    return combined


def _is_helper_or_legacy_group(hass: HomeAssistant, entity_id: str) -> bool:
    """True for legacy ``group.*`` and helper/YAML groups.

    Recognizes:
    * ``group.*`` (old-style groups)
    * entity-registry ``platform == \"group\"`` (helpers with a unique_id)
    * ``entity_sources`` domain ``group`` (loaded YAML ``platform: group``
      entities, including those without a unique_id / registry entry)
    """
    entity_id = _normalize_entity_id(entity_id)
    if not entity_id:
        return False
    if entity_id.startswith("group."):
        return True
    entry = er.async_get(hass).async_get(entity_id)
    if entry is not None and entry.platform == "group":
        return True
    source = entity_sources(hass).get(entity_id)
    return source is not None and source.get("domain") == "group"


def _entity_id_attr_members(
    hass: HomeAssistant, entity_id: str
) -> list[str] | None:
    """Return ``entity_id`` attribute members when present as str/list of ids.

    Returns ``None`` when the state or attribute is absent/unreadable.
    """
    state = hass.states.get(entity_id)
    if state is None:
        return None
    raw = state.attributes.get(ATTR_ENTITY_ID)
    if raw is None:
        return None
    if isinstance(raw, str):
        items = [raw]
    elif isinstance(raw, (list, tuple, set)):
        items = list(raw)
    else:
        return None
    members: list[str] = []
    for item in items:
        if not isinstance(item, str):
            continue
        normalized = _normalize_entity_id(item)
        if normalized:
            members.append(normalized)
    return members


def _require_group_members(hass: HomeAssistant, entity_id: str) -> list[str]:
    """Return members of a known helper/legacy group, or fail closed."""
    members = _entity_id_attr_members(hass, entity_id)
    if members is None:
        raise HomeAssistantError(
            f"Cannot determine members of group '{entity_id}' "
            "(state missing or entity_id attribute unavailable); "
            "refusing to continue."
        )
    return members


def _deny_unknown_aggregate(entity_id: str) -> None:
    """Refuse unrecognized controlling aggregates that expose ``entity_id``."""
    raise HomeAssistantError(
        f"Entity '{entity_id}' exposes member entity_ids but is not a "
        "recognized helper or legacy group; refusing to continue while "
        "exclusions/member checks are active."
    )


def _expand_entity_id_attributes(
    hass: HomeAssistant,
    entity_ids: set[str],
    *,
    leave_domains: frozenset[str] = frozenset(),
    fail_missing: bool = False,
) -> set[str]:
    """Recursively expand helper/legacy/YAML groups via ``entity_id``.

    Known groups: ``group.*``, registry ``platform == \"group\"``, and
    ``entity_sources`` domain ``group``. Entities whose domain is in
    ``leave_domains`` (typically ``scene``) stay as leaf targets. Known
    groups whose members cannot be read fail closed. Any other entity that
    exposes an ``entity_id`` member list fails closed (never treated as a
    silent leaf). When ``fail_missing`` is set (exclude expansion), entities
    with no state that are not known groups also fail closed — so an
    unloaded YAML group listed in ``target.exclude`` cannot be ignored.
    Cycles fail closed.
    """
    result: set[str] = set()
    visiting: set[str] = set()
    done: set[str] = set()

    def _walk(entity_id: str) -> None:
        entity_id = _normalize_entity_id(entity_id)
        if not entity_id:
            return
        if entity_id in visiting:
            raise HomeAssistantError(
                f"Cycle detected while expanding group/scene members at "
                f"'{entity_id}'."
            )
        if entity_id in done:
            return
        visiting.add(entity_id)
        domain = entity_id.split(".", 1)[0]
        if domain in leave_domains:
            result.add(entity_id)
        elif _is_helper_or_legacy_group(hass, entity_id):
            for member in _require_group_members(hass, entity_id):
                _walk(member)
        else:
            nested = _entity_id_attr_members(hass, entity_id)
            if nested is not None:
                _deny_unknown_aggregate(entity_id)
            elif fail_missing and hass.states.get(entity_id) is None:
                raise HomeAssistantError(
                    f"Excluded entity '{entity_id}' has no state "
                    "(possibly an unloaded group); refusing to continue so "
                    "its members cannot be acted on through another target."
                )
            result.add(entity_id)
        visiting.remove(entity_id)
        done.add(entity_id)

    # First pass: GenericGroup / legacy group.* expansion from HA helpers.
    prelim = _normalize_entity_id_set(
        group_helper.expand_entity_ids(hass, list(entity_ids))
    )
    for entity_id in prelim | _normalize_entity_id_set(entity_ids):
        _walk(entity_id)
    return result


def _controlled_members_including_groups(
    hass: HomeAssistant, entity_ids: set[str] | list[str]
) -> set[str]:
    """Expand scene and helper/legacy/YAML-group members recursively.

    Scenes always expand their ``entity_id`` list when present. Known helper
    and legacy groups expand (fail closed when members cannot be read). Any
    other entity that exposes an ``entity_id`` member list fails closed —
    never treated as a silent leaf.
    """
    members: set[str] = set()
    visiting: set[str] = set()

    def _walk(entity_id: str) -> None:
        entity_id = _normalize_entity_id(entity_id)
        if not entity_id:
            return
        if entity_id in visiting:
            raise HomeAssistantError(
                f"Cycle detected while expanding members at '{entity_id}'."
            )
        if entity_id in members:
            return
        visiting.add(entity_id)
        domain = entity_id.split(".", 1)[0]
        if domain == "scene":
            nested = _entity_id_attr_members(hass, entity_id)
            if nested is None:
                members.add(entity_id)
            else:
                for child in nested:
                    _walk(child)
        elif _is_helper_or_legacy_group(hass, entity_id):
            for child in _require_group_members(hass, entity_id):
                _walk(child)
        else:
            nested = _entity_id_attr_members(hass, entity_id)
            if nested is not None:
                _deny_unknown_aggregate(entity_id)
            members.add(entity_id)
        visiting.remove(entity_id)

    for entity_id in entity_ids:
        _walk(entity_id)
    return members


def _extract_selector_entity_ids(
    hass: HomeAssistant, mapping: dict[str, Any], *, expand_group: bool
) -> set[str]:
    """Resolve a selector mapping to normalized entity ids."""
    if not mapping:
        return set()
    normalized = _normalize_selector_entity_ids(mapping)
    selected = async_extract_referenced_entity_ids(
        hass, TargetSelection(normalized), expand_group=expand_group
    )
    return _normalize_entity_id_set(
        set(selected.referenced) | set(selected.indirectly_referenced)
    )


def _deny_scenes_controlling_excluded(
    hass: HomeAssistant, entity_ids: set[str], excluded: set[str]
) -> None:
    """Reject scene targets that would still affect an excluded entity."""
    for entity_id in sorted(entity_ids):
        if not entity_id.startswith("scene."):
            continue
        members = _controlled_members_including_groups(hass, [entity_id])
        overlap = members & excluded
        if overlap:
            raise HomeAssistantError(
                f"Scene '{entity_id}' controls excluded entit(ies) "
                f"({', '.join(sorted(overlap))}); cannot activate it when those "
                "entities are excluded."
            )


def _resolve_target_entity_ids(
    hass: HomeAssistant,
    target: dict[str, Any] | None,
    data: dict[str, Any] | None = None,
) -> tuple[set[str], set[str]]:
    """Expand targets to entity ids and apply ``target.exclude``.

    Returns ``(included_entity_ids, excluded_entity_ids)`` (both normalized).

    When exclusions are present, helper groups (light/switch/cover/…) and
    old-style groups are expanded via their ``entity_id`` attribute so excluded
    members cannot be reached indirectly; scenes that still control an excluded
    member (including via nested groups) are denied. Excluded scenes themselves
    are kept as leaves (so other scene targets can still run). An excluded
    entity with no state (e.g. an unloaded YAML group) fails closed.
    """
    combined = _merge_target_selectors(target, data)
    exclude_cfg = combined.pop(CONF_EXCLUDE, None)
    include_keys = {key: combined[key] for key in _TARGET_KEYS if key in combined}
    if not include_keys:
        excluded_only = (
            _expand_entity_id_attributes(
                hass,
                _extract_selector_entity_ids(
                    hass, exclude_cfg, expand_group=True
                ),
                leave_domains=frozenset({"scene"}),
                fail_missing=True,
            )
            if exclude_cfg
            else set()
        )
        return set(), excluded_only

    entity_ids = _extract_selector_entity_ids(
        hass, include_keys, expand_group=True
    )
    excluded: set[str] = set()
    if exclude_cfg:
        # Resolve exclude selectors (area/device/label/floor/entity), then
        # recursively expand helper/old-style groups so excluding a group or a
        # label that matches a group removes its members. Keep scenes as leaves
        # so excluding one scene does not deny the whole call. Fail closed when
        # an excluded id has no state (unloaded YAML group).
        excluded = _expand_entity_id_attributes(
            hass,
            _extract_selector_entity_ids(hass, exclude_cfg, expand_group=True),
            leave_domains=frozenset({"scene"}),
            fail_missing=True,
        )
        entity_ids -= excluded
        # Expand remaining helper groups into members; keep scenes as leaves
        # for the service call (denied separately if they reach excluded).
        entity_ids = _expand_entity_id_attributes(
            hass, entity_ids, leave_domains=frozenset({"scene"})
        )
        entity_ids -= excluded
        _deny_scenes_controlling_excluded(hass, entity_ids, excluded)
    return entity_ids, excluded


def _ensure_entities_exposed(
    hass: HomeAssistant, entity_ids: set[str], assistant: str
) -> list[str]:
    """Require every entity to exist and be exposed to Assist.

    Raises when the set is empty after filtering, or any entity is missing /
    unexposed.
    """
    if not entity_ids:
        raise HomeAssistantError(
            "No entities matched the custom tool target (or none are exposed)."
        )
    exposed: list[str] = []
    for entity_id in sorted(entity_ids):
        entity_id = entity_id.strip()
        if not entity_id:
            continue
        if not hass.states.get(entity_id):
            raise HomeAssistantError(f"Entity '{entity_id}' not found.")
        try:
            is_exposed = async_should_expose(hass, assistant, entity_id)
        except Exception:  # noqa: BLE001
            LOGGER.debug(
                "Exposure check unavailable for %s; denying custom tool",
                entity_id,
                exc_info=True,
            )
            is_exposed = False
        if not is_exposed:
            raise HomeAssistantError(
                f"Entity '{entity_id}' is not exposed to Assist."
            )
        exposed.append(entity_id)
    if not exposed:
        raise HomeAssistantError(
            "No entities matched the custom tool target (or none are exposed)."
        )
    return exposed


def _scene_controlled_entity_ids(
    hass: HomeAssistant, scene_entity_ids: list[str] | set[str]
) -> set[str]:
    """Return entities controlled by the given scenes (``entity_id`` attr)."""
    members: set[str] = set()
    for scene_id in scene_entity_ids:
        state = hass.states.get(scene_id)
        if state is None:
            raise HomeAssistantError(f"Entity '{scene_id}' not found.")
        raw = state.attributes.get(ATTR_ENTITY_ID)
        if raw is None:
            continue
        if isinstance(raw, str):
            items = [raw]
        elif isinstance(raw, (list, tuple, set)):
            items = list(raw)
        else:
            raise HomeAssistantError(
                f"Scene '{scene_id}' has an invalid entity_id attribute."
            )
        for item in items:
            if not isinstance(item, str):
                continue
            entity_id = item.strip()
            if entity_id:
                members.add(entity_id)
    return members


def _is_numeric_value(value: Any) -> bool:
    """True for int/float values that are not bool (bool is a subclass of int)."""
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _inferred_schema_type(schema: dict[str, Any]) -> str | None:
    """Infer a JSON Schema type from constraints when ``type`` is omitted."""
    declared = schema.get("type")
    if isinstance(declared, str):
        return declared
    keys = set(schema)
    if keys & _NUMERIC_CONSTRAINT_KEYS:
        return "number"
    if keys & _STRING_CONSTRAINT_KEYS:
        return "string"
    if keys & _ARRAY_CONSTRAINT_KEYS:
        return "array"
    if keys & _OBJECT_CONSTRAINT_KEYS:
        return "object"
    return None


def _arg_label(path: str) -> str:
    """Human-readable argument path for error messages."""
    return path or "arguments"


def _child_path(parent: str, child: str) -> str:
    return f"{parent}.{child}" if parent else child


def _index_path(parent: str, index: int) -> str:
    return f"{parent}[{index}]" if parent else f"[{index}]"


def _ensure_schema_type(path: str, expected: str, value: Any) -> None:
    """Require ``value`` to match ``expected`` JSON Schema type."""
    label = _arg_label(path)
    if expected == "null":
        if value is not None:
            raise HomeAssistantError(f"Argument '{label}' must be null.")
        return
    if expected not in _TYPE_MAP:
        return
    if expected in ("integer", "number") and isinstance(value, bool):
        raise HomeAssistantError(
            f"Argument '{label}' must be a "
            f"{'number' if expected == 'number' else 'integer'}."
        )
    if not isinstance(value, _TYPE_MAP[expected]):
        raise HomeAssistantError(f"Argument '{label}' must be of type {expected}.")
    if expected in ("integer", "number") and isinstance(value, float):
        if not math.isfinite(value):
            raise HomeAssistantError(
                f"Argument '{label}' must be a finite number."
            )
        if expected == "integer" and not float(value).is_integer():
            raise HomeAssistantError(f"Argument '{label}' must be an integer.")


def _validate_property_constraints(
    path: str, prop: dict[str, Any], value: Any
) -> None:
    """Enforce enum / numeric / length / pattern / item-count constraints."""
    label = _arg_label(path)
    if "enum" in prop:
        enum_values = prop["enum"]
        if isinstance(enum_values, list) and value not in enum_values:
            raise HomeAssistantError(
                f"Argument '{label}' must be one of {enum_values!r}."
            )

    if _is_numeric_value(value):
        if isinstance(value, float) and not math.isfinite(value):
            raise HomeAssistantError(
                f"Argument '{label}' must be a finite number."
            )
        if "minimum" in prop and value < prop["minimum"]:
            raise HomeAssistantError(
                f"Argument '{label}' must be >= {prop['minimum']}."
            )
        if "maximum" in prop and value > prop["maximum"]:
            raise HomeAssistantError(
                f"Argument '{label}' must be <= {prop['maximum']}."
            )
        if "exclusiveMinimum" in prop and value <= prop["exclusiveMinimum"]:
            raise HomeAssistantError(
                f"Argument '{label}' must be > {prop['exclusiveMinimum']}."
            )
        if "exclusiveMaximum" in prop and value >= prop["exclusiveMaximum"]:
            raise HomeAssistantError(
                f"Argument '{label}' must be < {prop['exclusiveMaximum']}."
            )

    if isinstance(value, str):
        if "minLength" in prop and len(value) < prop["minLength"]:
            raise HomeAssistantError(
                f"Argument '{label}' must be at least {prop['minLength']} "
                "characters."
            )
        if "maxLength" in prop and len(value) > prop["maxLength"]:
            raise HomeAssistantError(
                f"Argument '{label}' must be at most {prop['maxLength']} "
                "characters."
            )
        if "pattern" in prop:
            pattern = prop["pattern"]
            if not isinstance(pattern, str) or re.search(pattern, value) is None:
                raise HomeAssistantError(
                    f"Argument '{label}' must match pattern {pattern!r}."
                )

    if isinstance(value, list):
        if "minItems" in prop and len(value) < prop["minItems"]:
            raise HomeAssistantError(
                f"Argument '{label}' must have at least {prop['minItems']} items."
            )
        if "maxItems" in prop and len(value) > prop["maxItems"]:
            raise HomeAssistantError(
                f"Argument '{label}' must have at most {prop['maxItems']} items."
            )


def _validate_value_against_schema(
    path: str, schema: dict[str, Any], value: Any
) -> None:
    """Recursively validate a value against a JSON Schema fragment."""
    expected = _inferred_schema_type(schema)
    if expected is not None:
        _ensure_schema_type(path, expected, value)

    _validate_property_constraints(path, schema, value)

    if isinstance(value, list) and isinstance(schema.get("items"), dict):
        item_schema = schema["items"]
        for index, item in enumerate(value):
            _validate_value_against_schema(
                _index_path(path, index), item_schema, item
            )

    if isinstance(value, dict):
        properties = schema.get("properties") or {}
        if not isinstance(properties, dict):
            properties = {}
        additional = schema.get("additionalProperties", True)
        if additional is False:
            unexpected = [key for key in value if key not in properties]
            if unexpected:
                where = f" under '{path}'" if path else ""
                raise HomeAssistantError(
                    f"Unexpected argument(s){where}: "
                    + ", ".join(sorted(unexpected))
                )
        required = schema.get("required") or []
        if isinstance(required, list):
            missing = [key for key in required if key not in value]
            if missing:
                where = f" under '{path}'" if path else ""
                raise HomeAssistantError(
                    f"Missing required argument(s){where}: "
                    + ", ".join(missing)
                )
        for key, child in value.items():
            if key not in properties or not isinstance(properties[key], dict):
                continue
            _validate_value_against_schema(
                _child_path(path, key), properties[key], child
            )


def _validate_tool_args(
    parameters: dict[str, Any], tool_args: dict[str, Any]
) -> None:
    """Lightweight JSON Schema object validation for tool arguments."""
    if not isinstance(tool_args, dict):
        raise HomeAssistantError("Tool arguments must be an object.")
    _validate_value_against_schema("", parameters, tool_args)


def _tool_result(data: dict[str, Any]) -> Any:
    if ToolResult is not None:
        return ToolResult(data=data)
    return data


def _strip_target_keys(data: dict[str, Any]) -> dict[str, Any]:
    """Remove target selector keys from service data (moved to target=).

    ``exclude`` in ``data`` is preserved so named script fields named
    ``exclude`` keep working; only ``target.exclude`` is a selector.
    """
    return {key: value for key, value in data.items() if key not in _TARGET_KEY_SET}


class CustomYamlTool(llm.Tool):
    """llm.Tool backed by a validated custom YAML definition."""

    def __init__(self, definition: CustomToolDefinition) -> None:
        self.name = definition.name
        self.description = definition.description
        self.parameters = _empty_parameters_schema()
        self.parameters_json_schema = definition.parameters
        self.integration = DOMAIN
        self._action = definition.action
        annotations_cls = getattr(llm, "ToolAnnotations", None)
        if annotations_cls is not None:
            action_type = definition.action.get("type")
            self.annotations = annotations_cls(
                read_only=action_type == ACTION_TEMPLATE,
                destructive=action_type != ACTION_TEMPLATE,
                idempotent=False,
                open_world=False,
            )

    @property
    def action_type(self) -> str:
        """Return the action type (service, script, or template)."""
        return str(self._action.get("type") or "")

    @property
    def controls_devices(self) -> bool:
        """True when this tool can call Home Assistant services/scripts."""
        return self.action_type in _DEVICE_CONTROLLING_ACTIONS

    @property
    def is_template_action(self) -> bool:
        """True when this tool is a read-only template action."""
        return self.action_type == ACTION_TEMPLATE

    async def async_call(
        self,
        hass: HomeAssistant,
        tool_input: llm.ToolInput,
        llm_context: llm.LLMContext,
    ) -> Any:
        """Execute the custom tool; errors become ChatLog tool errors."""
        try:
            _validate_tool_args(self.parameters_json_schema, tool_input.tool_args)
            action_type = self._action.get("type")
            if action_type == ACTION_TEMPLATE:
                return await self._run_template(hass, tool_input)
            return await self._run_service(hass, tool_input, llm_context)
        except TemplateError as err:
            raise HomeAssistantError(f"Template error: {err}") from err
        except HomeAssistantError:
            raise
        except Exception as err:  # noqa: BLE001
            LOGGER.error(
                "Custom tool %s failed: %s",
                self.name,
                exception_log_meta(err),
            )
            LOGGER.debug(
                "Custom tool %s failed detail: %s",
                self.name,
                err,
                exc_info=True,
            )
            raise HomeAssistantError(f"Custom tool failed: {err}") from err

    async def _run_template(
        self, hass: HomeAssistant, tool_input: llm.ToolInput
    ) -> Any:
        # limited=True: format/transform tool arguments only — no states()/hass.
        template = Template(str(self._action["value_template"]), hass)
        rendered = template.async_render(
            dict(tool_input.tool_args), parse_result=True, limited=True
        )
        if isinstance(rendered, dict):
            return _tool_result(rendered)
        return _tool_result({"result": rendered})

    async def _run_service(
        self,
        hass: HomeAssistant,
        tool_input: llm.ToolInput,
        llm_context: llm.LLMContext,
    ) -> Any:
        action_type = str(self._action.get("type"))
        domain, service = _resolve_service(self._action, action_type)
        if not domain or not service:
            raise HomeAssistantError(
                "Custom tool service is not configured or uses an invalid "
                "domain/service id."
            )
        if not _is_allowed_service(domain, service):
            raise HomeAssistantError(
                f"Service {domain}.{service} is not on the custom-tools allowlist."
            )

        variables = dict(tool_input.tool_args)
        data = _render_templates(
            copy.deepcopy(self._action.get("data") or {}), hass, variables
        )
        target = _render_templates(
            copy.deepcopy(self._action.get("target") or {}), hass, variables
        )
        if not isinstance(data, dict):
            raise HomeAssistantError("Rendered action.data must be a mapping.")
        # ``data.exclude`` is script-only; reject after template render too
        # (config-time checks only see static mappings).
        if domain != "script" and CONF_EXCLUDE in data:
            raise HomeAssistantError(
                "data.exclude is only allowed for script actions; "
                "put exclusions under target.exclude."
            )
        if target and not isinstance(target, dict):
            raise HomeAssistantError("Rendered action.target must be a mapping.")
        target_dict = target if isinstance(target, dict) else {}

        merged_selectors = _merge_target_selectors(target_dict, data)
        had_selectors = bool(
            any(key in merged_selectors for key in _TARGET_KEYS)
            or CONF_EXCLUDE in merged_selectors
        )
        entity_ids, excluded_ids = _resolve_target_entity_ids(
            hass, target_dict, data
        )
        # Script exposure applies for both ``type: script`` and
        # ``type: service`` with ``service: script.<name>``.
        if domain == "script":
            script_entity = f"script.{service}"
            if script_entity in excluded_ids:
                raise HomeAssistantError(
                    f"Script '{script_entity}' is excluded by the target."
                )
            entity_ids.add(script_entity)
            had_selectors = True

        assistant = llm_context.assistant or "conversation"
        # ``scene.apply`` may use ``target.exclude`` alone (entities live in
        # ``data.entities``); don't treat exclude-only as an empty target miss.
        exclude_only = CONF_EXCLUDE in merged_selectors and not any(
            key in merged_selectors for key in _TARGET_KEYS
        )
        if entity_ids:
            exposed = _ensure_entities_exposed(hass, entity_ids, assistant)
        elif had_selectors and not (
            exclude_only and domain == "scene" and service == "apply"
        ):
            exposed = _ensure_entities_exposed(hass, entity_ids, assistant)
        else:
            # No entity targeting — still blocked for most allowlisted services
            # that require a target; HA will validate. Script-without-entity is
            # not reachable because script domain always adds the script entity.
            exposed = []

        # scene.turn_on applies member states; require every controlled entity
        # (recursively expanding nested groups) to be Assist-exposed too, and
        # deny when any member is excluded.
        if domain == "scene" and exposed:
            members = _controlled_members_including_groups(hass, exposed)
            if members & excluded_ids:
                raise HomeAssistantError(
                    "Scene controls excluded entit(ies): "
                    + ", ".join(sorted(members & excluded_ids))
                )
            if members:
                _ensure_entities_exposed(hass, members, assistant)

        service_data = _strip_target_keys(dict(data))

        # scene.apply takes arbitrary entities in data.entities — expand nested
        # groups, require Assist exposure on both original keys and leaves, and
        # respect exclusions.
        if domain == "scene" and service == "apply":
            raw_entities = service_data.get("entities")
            if isinstance(raw_entities, dict) and raw_entities:
                original_ids = _normalize_entity_id_set(
                    [key for key in raw_entities if isinstance(key, str)]
                )
                apply_ids = _controlled_members_including_groups(
                    hass, original_ids
                )
                if apply_ids & excluded_ids:
                    raise HomeAssistantError(
                        "scene.apply entities include excluded entit(ies): "
                        + ", ".join(sorted(apply_ids & excluded_ids))
                    )
                # Original keys (e.g. an unexposed helper group) must be
                # exposed even when their expanded members are.
                _ensure_entities_exposed(hass, original_ids, assistant)
                _ensure_entities_exposed(hass, apply_ids, assistant)

        call_kwargs: dict[str, Any] = {
            "blocking": True,
            "context": llm_context.context,
        }
        if exposed:
            call_kwargs["target"] = {ATTR_ENTITY_ID: exposed}
        elif had_selectors and not (
            exclude_only and domain == "scene" and service == "apply"
        ):
            raise HomeAssistantError(
                "No entities matched the custom tool target (or none are exposed)."
            )

        try:
            response = await hass.services.async_call(
                domain,
                service,
                service_data,
                return_response=True,
                **call_kwargs,
            )
        except ServiceValidationError as err:
            if "return_response" not in str(err):
                raise
            response = await hass.services.async_call(
                domain,
                service,
                service_data,
                return_response=False,
                **call_kwargs,
            )
        if response is None:
            return _tool_result({"success": True})
        if isinstance(response, dict):
            return _tool_result(response)
        return _tool_result({"result": response})


class _CustomToolsAPI(llm.API):
    """Minimal API used when only custom tools are attached."""

    def __init__(self, hass: HomeAssistant) -> None:
        super().__init__(
            hass=hass,
            id=f"{DOMAIN}_custom_tools",
            name="Grok custom tools",
        )

    async def async_get_api_instance(
        self, llm_context: llm.LLMContext
    ) -> llm.APIInstance:
        return llm.APIInstance(
            api=self,
            api_prompt="Custom tools are available.",
            llm_context=llm_context,
            tools=[],
        )


def build_custom_tools(raw: str | None) -> list[CustomYamlTool]:
    """Build tool instances from option text; empty on invalid/empty YAML."""
    try:
        definitions = parse_custom_tools_yaml(raw)
    except CustomToolsValidationError as err:
        LOGGER.warning(
            "Ignoring invalid custom tools YAML: %s", type(err).__name__
        )
        LOGGER.debug("Ignoring invalid custom tools YAML detail: %s", err.message)
        return []
    return [CustomYamlTool(defn) for defn in definitions]


def filter_custom_tools_for_mode(
    tools: list[CustomYamlTool], interaction_mode: str | None
) -> list[CustomYamlTool]:
    """In chat-only mode, keep only explicit template actions (fail closed)."""
    if interaction_mode != "chat_only":
        return tools
    return [tool for tool in tools if tool.is_template_action]


@callback
def attach_custom_tools_to_chat_log(
    chat_log: Any,
    tools: list[CustomYamlTool],
    *,
    hass: HomeAssistant,
    llm_context: llm.LLMContext | None = None,
) -> None:
    """Append custom tools to ``chat_log.llm_api``, creating one if needed."""
    if not tools:
        return
    existing_names = set()
    existing_lower = set()
    if chat_log.llm_api is not None:
        existing_names = {tool.name for tool in chat_log.llm_api.tools}
        existing_lower = {name.lower() for name in existing_names}
    to_add = [
        tool
        for tool in tools
        if tool.name not in existing_names
        and tool.name.lower() not in existing_lower
        and not _is_reserved_tool_name(tool.name)
    ]
    if not to_add:
        return
    if chat_log.llm_api is not None:
        chat_log.llm_api.tools.extend(to_add)
        return

    context = llm_context or llm.LLMContext(
        platform=DOMAIN,
        context=None,
        language=None,
        assistant="conversation",
        device_id=None,
    )
    api = _CustomToolsAPI(hass)
    chat_log.llm_api = llm.APIInstance(
        api=api,
        api_prompt="Custom Home Assistant tools are available.",
        llm_context=context,
        tools=list(to_add),
    )
