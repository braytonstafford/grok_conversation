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
from homeassistant.helpers import llm
from homeassistant.helpers.target import (
    TargetSelection,
    async_extract_referenced_entity_ids,
)
from homeassistant.helpers.template import Template

from .const import DOMAIN, LOGGER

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
# Selector keys plus the nested ``exclude`` block (HA target shape).
_TARGET_AND_EXCLUDE_KEYS = (*_TARGET_KEYS, CONF_EXCLUDE)

ACTION_SERVICE = "service"
ACTION_SCRIPT = "script"
ACTION_TEMPLATE = "template"
_ALLOWED_ACTIONS = frozenset({ACTION_SERVICE, ACTION_SCRIPT, ACTION_TEMPLATE})
# Service/script actions can control devices; template actions are read-only.
_DEVICE_CONTROLLING_ACTIONS = frozenset({ACTION_SERVICE, ACTION_SCRIPT})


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
    unknown = set(parameters) - _PARAM_ROOT_KEYS
    if unknown:
        raise CustomToolsValidationError(
            f"{prefix} ('{name}'): unsupported parameters keys: "
            f"{', '.join(sorted(unknown))}.",
        )
    params = copy.deepcopy(parameters)
    params.setdefault("type", "object")
    params.setdefault("properties", {})
    if not isinstance(params["properties"], dict):
        raise CustomToolsValidationError(
            f"{prefix} ('{name}'): parameters.properties must be a mapping.",
        )
    for prop_name, prop_schema in params["properties"].items():
        if not isinstance(prop_name, str) or not prop_name:
            raise CustomToolsValidationError(
                f"{prefix} ('{name}'): property names must be non-empty strings.",
            )
        if not isinstance(prop_schema, dict):
            raise CustomToolsValidationError(
                f"{prefix} ('{name}'): property '{prop_name}' must be a mapping.",
            )
        unknown_prop = set(prop_schema) - _PROP_KEYS
        if unknown_prop:
            raise CustomToolsValidationError(
                f"{prefix} ('{name}'): unsupported keys on property "
                f"'{prop_name}': {', '.join(sorted(unknown_prop))}.",
            )
        prop_type = prop_schema.get("type")
        if prop_type is not None and prop_type not in _ALLOWED_JSON_TYPES:
            raise CustomToolsValidationError(
                f"{prefix} ('{name}'): property '{prop_name}' has invalid "
                f"type {prop_type!r}.",
            )
        if "enum" in prop_schema and not isinstance(prop_schema["enum"], list):
            raise CustomToolsValidationError(
                f"{prefix} ('{name}'): property '{prop_name}' enum must be a list.",
            )
    required = params.get("required")
    if required is not None:
        if not isinstance(required, list) or not all(
            isinstance(item, str) for item in required
        ):
            raise CustomToolsValidationError(
                f"{prefix} ('{name}'): parameters.required must be a list of strings.",
            )
        missing = [item for item in required if item not in params["properties"]]
        if missing:
            raise CustomToolsValidationError(
                f"{prefix} ('{name}'): required lists unknown properties: "
                f"{', '.join(missing)}.",
            )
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
    for key in ("data", "target"):
        if key in action and action[key] is not None and not isinstance(
            action[key], (dict, list, str)
        ):
            raise CustomToolsValidationError(
                f"{prefix} ('{name}'): action.{key} must be a mapping, "
                "list, or template string.",
            )
        if isinstance(action.get(key), dict):
            _reject_match_all_in_mapping(prefix, name, action[key])


def _reject_match_all_in_mapping(
    prefix: str, name: str, mapping: dict[str, Any]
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
    exclude = mapping.get(CONF_EXCLUDE)
    if isinstance(exclude, dict):
        # Nested exclude uses the same selector keys; nesting exclude is invalid.
        if CONF_EXCLUDE in exclude:
            raise CustomToolsValidationError(
                f"{prefix} ('{name}'): nested exclude blocks are not allowed.",
            )
        _reject_match_all_in_mapping(prefix, name, exclude)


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


def _merge_exclude_blocks(
    existing: dict[str, Any] | None, new: dict[str, Any]
) -> dict[str, Any]:
    """Combine exclude blocks from target and data by unioning selector keys."""
    if not isinstance(new, dict):
        raise HomeAssistantError("target.exclude must be a mapping.")
    if CONF_EXCLUDE in new:
        raise HomeAssistantError("Nested exclude blocks are not allowed.")
    merged: dict[str, Any] = dict(existing) if isinstance(existing, dict) else {}
    for key in _TARGET_KEYS:
        if key not in new:
            continue
        _reject_match_all(new[key])
        if key in merged:
            merged[key] = _combine_selector_values(merged[key], new[key])
        else:
            merged[key] = new[key]
    return merged


def _merge_target_selectors(
    *sources: dict[str, Any] | None,
) -> dict[str, Any]:
    """Collect entity/device/area/floor/label/exclude selectors from target and data.

    Matching keys from target and data are combined (union), never silently
    overwritten. ``exclude`` blocks are merged the same way.
    """
    combined: dict[str, Any] = {}
    for source in sources:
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
        if CONF_EXCLUDE in source and source[CONF_EXCLUDE] is not None:
            exclude_val = source[CONF_EXCLUDE]
            if not isinstance(exclude_val, dict):
                raise HomeAssistantError("target.exclude must be a mapping.")
            combined[CONF_EXCLUDE] = _merge_exclude_blocks(
                combined.get(CONF_EXCLUDE), exclude_val
            )
    return combined


def _resolve_target_entity_ids(
    hass: HomeAssistant, *sources: dict[str, Any] | None
) -> set[str]:
    """Expand area/device/label/floor/entity targets to concrete entity ids.

    Applies ``exclude`` by resolving it separately and subtracting. Works on HA
    versions that do not yet pass ``exclude`` through ``TargetSelection``.
    """
    combined = _merge_target_selectors(*sources)
    exclude_cfg = combined.pop(CONF_EXCLUDE, None)
    include_keys = {key: combined[key] for key in _TARGET_KEYS if key in combined}
    if not include_keys:
        return set()
    selected = async_extract_referenced_entity_ids(
        hass, TargetSelection(include_keys), expand_group=True
    )
    entity_ids = set(selected.referenced) | set(selected.indirectly_referenced)
    if exclude_cfg:
        # Groups in exclude are not expanded (matches HA target semantics).
        excluded = async_extract_referenced_entity_ids(
            hass, TargetSelection(exclude_cfg), expand_group=False
        )
        entity_ids -= set(excluded.referenced) | set(excluded.indirectly_referenced)
    return entity_ids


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


def _validate_property_constraints(
    key: str, prop: dict[str, Any], value: Any
) -> None:
    """Enforce enum / numeric / length / pattern / item-count constraints."""
    if "enum" in prop:
        enum_values = prop["enum"]
        if isinstance(enum_values, list) and value not in enum_values:
            raise HomeAssistantError(
                f"Argument '{key}' must be one of {enum_values!r}."
            )

    if _is_numeric_value(value):
        if "minimum" in prop and value < prop["minimum"]:
            raise HomeAssistantError(
                f"Argument '{key}' must be >= {prop['minimum']}."
            )
        if "maximum" in prop and value > prop["maximum"]:
            raise HomeAssistantError(
                f"Argument '{key}' must be <= {prop['maximum']}."
            )
        if "exclusiveMinimum" in prop and value <= prop["exclusiveMinimum"]:
            raise HomeAssistantError(
                f"Argument '{key}' must be > {prop['exclusiveMinimum']}."
            )
        if "exclusiveMaximum" in prop and value >= prop["exclusiveMaximum"]:
            raise HomeAssistantError(
                f"Argument '{key}' must be < {prop['exclusiveMaximum']}."
            )

    if isinstance(value, str):
        if "minLength" in prop and len(value) < prop["minLength"]:
            raise HomeAssistantError(
                f"Argument '{key}' must be at least {prop['minLength']} "
                "characters."
            )
        if "maxLength" in prop and len(value) > prop["maxLength"]:
            raise HomeAssistantError(
                f"Argument '{key}' must be at most {prop['maxLength']} "
                "characters."
            )
        if "pattern" in prop:
            pattern = prop["pattern"]
            if not isinstance(pattern, str) or re.search(pattern, value) is None:
                raise HomeAssistantError(
                    f"Argument '{key}' must match pattern {pattern!r}."
                )

    if isinstance(value, list):
        if "minItems" in prop and len(value) < prop["minItems"]:
            raise HomeAssistantError(
                f"Argument '{key}' must have at least {prop['minItems']} items."
            )
        if "maxItems" in prop and len(value) > prop["maxItems"]:
            raise HomeAssistantError(
                f"Argument '{key}' must have at most {prop['maxItems']} items."
            )


def _validate_tool_args(
    parameters: dict[str, Any], tool_args: dict[str, Any]
) -> None:
    """Lightweight JSON Schema object validation for tool arguments."""
    if not isinstance(tool_args, dict):
        raise HomeAssistantError("Tool arguments must be an object.")
    properties = parameters.get("properties") or {}
    if not isinstance(properties, dict):
        properties = {}

    # additionalProperties: false rejects undeclared keys (default allows them).
    additional = parameters.get("additionalProperties", True)
    if additional is False:
        unexpected = [key for key in tool_args if key not in properties]
        if unexpected:
            raise HomeAssistantError(
                "Unexpected argument(s): " + ", ".join(sorted(unexpected))
            )

    required = parameters.get("required") or []
    if isinstance(required, list):
        missing = [key for key in required if key not in tool_args]
        if missing:
            raise HomeAssistantError(
                f"Missing required argument(s): {', '.join(missing)}"
            )

    type_map = {
        "string": str,
        "integer": int,
        "number": (int, float),
        "boolean": bool,
        "object": dict,
        "array": list,
    }
    for key, value in tool_args.items():
        if key not in properties:
            continue
        prop = properties[key]
        if not isinstance(prop, dict):
            continue
        expected = prop.get("type")
        if expected in type_map:
            # bool is a subclass of int — reject it for integer/number types.
            if expected in ("integer", "number") and isinstance(value, bool):
                raise HomeAssistantError(
                    f"Argument '{key}' must be a "
                    f"{'number' if expected == 'number' else 'integer'}."
                )
            if not isinstance(value, type_map[expected]):
                raise HomeAssistantError(
                    f"Argument '{key}' must be of type {expected}."
                )

        _validate_property_constraints(key, prop, value)


def _tool_result(data: dict[str, Any]) -> Any:
    if ToolResult is not None:
        return ToolResult(data=data)
    return data


def _strip_target_keys(data: dict[str, Any]) -> dict[str, Any]:
    """Remove target selector keys (and exclude) from service data."""
    return {
        key: value
        for key, value in data.items()
        if key not in _TARGET_AND_EXCLUDE_KEYS
    }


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
            LOGGER.exception("Custom tool %s failed: %s", self.name, err)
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
        if target and not isinstance(target, dict):
            raise HomeAssistantError("Rendered action.target must be a mapping.")
        target_dict = target if isinstance(target, dict) else {}

        merged_selectors = _merge_target_selectors(target_dict, data)
        had_selectors = bool(
            any(key in merged_selectors for key in _TARGET_KEYS)
            or CONF_EXCLUDE in merged_selectors
        )
        entity_ids = _resolve_target_entity_ids(hass, target_dict, data)
        # Script exposure applies for both ``type: script`` and
        # ``type: service`` with ``service: script.<name>``.
        if domain == "script":
            entity_ids.add(f"script.{service}")
            had_selectors = True

        assistant = llm_context.assistant or "conversation"
        if had_selectors or entity_ids:
            exposed = _ensure_entities_exposed(hass, entity_ids, assistant)
        else:
            # No entity targeting — still blocked for most allowlisted services
            # that require a target; HA will validate. Script-without-entity is
            # not reachable because script domain always adds the script entity.
            exposed = []

        # scene.turn_on applies member states; require every controlled entity
        # (from the scene's entity_id attribute) to be Assist-exposed too.
        if domain == "scene" and exposed:
            members = _scene_controlled_entity_ids(hass, exposed)
            if members:
                _ensure_entities_exposed(hass, members, assistant)

        service_data = _strip_target_keys(dict(data))
        call_kwargs: dict[str, Any] = {
            "blocking": True,
            "context": llm_context.context,
        }
        if exposed:
            call_kwargs["target"] = {ATTR_ENTITY_ID: exposed}
        elif had_selectors:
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
        LOGGER.warning("Ignoring invalid custom tools YAML: %s", err.message)
        return []
    return [CustomYamlTool(defn) for defn in definitions]


def filter_custom_tools_for_mode(
    tools: list[CustomYamlTool], interaction_mode: str | None
) -> list[CustomYamlTool]:
    """Drop device-controlling tools in chat-only mode; keep template tools."""
    if interaction_mode != "chat_only":
        return tools
    return [tool for tool in tools if not tool.controls_devices]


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
