"""Opt-in custom YAML tools for conversation subentries.

Users define tools in a multiline YAML option. Each tool has a name,
description, JSON Schema ``parameters``, and an ``action`` that is either:

* ``service`` / ``script`` — call a Home Assistant service with templated
  ``data`` / ``target``
* ``template`` — evaluate a Jinja ``value_template`` with the tool args

No arbitrary code. Template and service failures become tool errors for the
model. Entity targets must be exposed to Assist.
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
from homeassistant.core import HomeAssistant, callback
from homeassistant.exceptions import (
    HomeAssistantError,
    ServiceValidationError,
    TemplateError,
)
from homeassistant.helpers import llm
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
_TOOL_NAME_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9_]{0,63}$")

# Domains / services that must never be reachable via custom tools.
_BLOCKED_DOMAINS = frozenset(
    {
        "python_script",
        "shell_command",
        "hassio",
        "ssh",
        "command_line",
        "pyscript",
    }
)
_BLOCKED_SERVICES = frozenset(
    {
        ("homeassistant", "restart"),
        ("homeassistant", "stop"),
        ("homeassistant", "reload_all"),
        ("homeassistant", "reload_core_config"),
        ("homeassistant", "reload_custom_components"),
        ("recorder", "purge"),
        ("recorder", "purge_entities"),
        ("persistent_notification", "create"),
    }
)

ACTION_SERVICE = "service"
ACTION_SCRIPT = "script"
ACTION_TEMPLATE = "template"
_ALLOWED_ACTIONS = frozenset({ACTION_SERVICE, ACTION_SCRIPT, ACTION_TEMPLATE})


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
        if name in seen:
            raise CustomToolsValidationError(
                f"Duplicate custom tool name '{name}'.",
            )
        seen.add(name)
        description = item.get("description")
        if not isinstance(description, str) or not description.strip():
            raise CustomToolsValidationError(
                f"{prefix} ('{name}'): 'description' must be a non-empty string.",
            )
        parameters = item.get("parameters")
        if not isinstance(parameters, dict):
            raise CustomToolsValidationError(
                f"{prefix} ('{name}'): 'parameters' must be a JSON Schema object.",
            )
        if parameters.get("type", "object") != "object":
            raise CustomToolsValidationError(
                f"{prefix} ('{name}'): parameters.type must be 'object'.",
            )
        # Normalize a usable object schema for the model.
        params = copy.deepcopy(parameters)
        params.setdefault("type", "object")
        params.setdefault("properties", {})
        if not isinstance(params["properties"], dict):
            raise CustomToolsValidationError(
                f"{prefix} ('{name}'): parameters.properties must be a mapping.",
            )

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
            "(script actions may use 'script: script.my_script').",
        )
    if domain in _BLOCKED_DOMAINS or (domain, service) in _BLOCKED_SERVICES:
        raise CustomToolsValidationError(
            f"{prefix} ('{name}'): service '{domain}.{service}' is not "
            "allowed for custom tools.",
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


def _resolve_service(
    action: dict[str, Any], action_type: str
) -> tuple[str | None, str | None]:
    """Return (domain, service) for a service/script action."""
    if action_type == ACTION_SCRIPT:
        script_ref = action.get("script") or action.get("entity_id")
        if isinstance(script_ref, str) and script_ref.strip():
            script_id = script_ref.strip()
            if "." in script_id:
                domain, object_id = script_id.split(".", 1)
                if domain == "script":
                    return "script", object_id
            else:
                return "script", script_id
        # Fall through to generic service fields.

    service = action.get("service")
    if isinstance(service, str) and "." in service:
        domain, svc = service.split(".", 1)
        return domain.strip() or None, svc.strip() or None
    domain = action.get("domain")
    svc = action.get("service") if not (
        isinstance(service, str) and "." in service
    ) else None
    if isinstance(domain, str) and isinstance(svc, str) and "." not in svc:
        return domain.strip() or None, svc.strip() or None
    if isinstance(domain, str) and isinstance(service, str) and "." not in service:
        return domain.strip() or None, service.strip() or None
    return None, None


def validate_custom_tools_option(raw: str | None) -> str | None:
    """Validate option text; return an error key or None when valid.

    Empty string is valid (feature off). On structural errors returns a
    stable error key for the config flow; the exception message is logged.
    """
    try:
        parse_custom_tools_yaml(raw)
    except CustomToolsValidationError as err:
        LOGGER.debug("Custom tools validation failed: %s", err.message)
        return err.error_key
    return None


def _render_templates(value: Any, hass: HomeAssistant, variables: dict[str, Any]) -> Any:
    """Recursively render string templates inside data/target structures."""
    if isinstance(value, Template):
        return value.async_render(variables, parse_result=True)
    if isinstance(value, str):
        if "{{" in value or "{%" in value:
            return Template(value, hass).async_render(variables, parse_result=True)
        return value
    if isinstance(value, dict):
        return {
            key: _render_templates(item, hass, variables)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [_render_templates(item, hass, variables) for item in value]
    return value


def _collect_entity_ids(value: Any, found: set[str]) -> None:
    """Collect entity_id strings from rendered target/data structures."""
    if isinstance(value, str) and "." in value and " " not in value.strip():
        # Heuristic: domain.object_id
        domain = value.split(".", 1)[0]
        if domain.isidentifier() and domain.islower():
            found.add(value)
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if key in ("entity_id", "entity_ids") and isinstance(item, str):
                found.add(item)
            elif key in ("entity_id", "entity_ids") and isinstance(item, list):
                for entry in item:
                    if isinstance(entry, str):
                        found.add(entry)
            else:
                _collect_entity_ids(item, found)
        return
    if isinstance(value, list):
        for item in value:
            _collect_entity_ids(item, found)


def _validate_tool_args(
    parameters: dict[str, Any], tool_args: dict[str, Any]
) -> None:
    """Lightweight JSON Schema object validation for tool arguments."""
    if not isinstance(tool_args, dict):
        raise HomeAssistantError("Tool arguments must be an object.")
    required = parameters.get("required") or []
    if isinstance(required, list):
        missing = [key for key in required if key not in tool_args]
        if missing:
            raise HomeAssistantError(
                f"Missing required argument(s): {', '.join(missing)}"
            )
    properties = parameters.get("properties") or {}
    if not isinstance(properties, dict):
        return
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
        if expected in type_map and not isinstance(value, type_map[expected]):
            # Allow bool to fail isinstance(int) checks on older Python; ints
            # are accepted for "number".
            if expected == "number" and isinstance(value, bool):
                raise HomeAssistantError(
                    f"Argument '{key}' must be a number."
                )
            if expected == "integer" and isinstance(value, bool):
                raise HomeAssistantError(
                    f"Argument '{key}' must be an integer."
                )
            if expected == "number" and isinstance(value, (int, float)):
                continue
            raise HomeAssistantError(
                f"Argument '{key}' must be of type {expected}."
            )


def _tool_result(data: dict[str, Any]) -> Any:
    if ToolResult is not None:
        return ToolResult(data=data)
    return data


class CustomYamlTool(llm.Tool):
    """llm.Tool backed by a validated custom YAML definition."""

    def __init__(self, definition: CustomToolDefinition) -> None:
        self.name = definition.name
        self.description = definition.description
        self.parameters = _empty_parameters_schema()
        self.parameters_json_schema = definition.parameters
        self.integration = DOMAIN
        self._action = definition.action
        # 2026.10+ ToolAnnotations when available
        annotations_cls = getattr(llm, "ToolAnnotations", None)
        if annotations_cls is not None:
            action_type = definition.action.get("type")
            self.annotations = annotations_cls(
                read_only=action_type == ACTION_TEMPLATE,
                destructive=action_type != ACTION_TEMPLATE,
                idempotent=False,
                open_world=False,
            )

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
        template = Template(str(self._action["value_template"]), hass)
        rendered = template.async_render(
            dict(tool_input.tool_args), parse_result=True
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
            raise HomeAssistantError("Custom tool service is not configured.")
        if domain in _BLOCKED_DOMAINS or (domain, service) in _BLOCKED_SERVICES:
            raise HomeAssistantError(
                f"Service {domain}.{service} is not allowed for custom tools."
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

        entity_ids: set[str] = set()
        _collect_entity_ids(target, entity_ids)
        _collect_entity_ids(data, entity_ids)
        # Script entity itself must be exposed when calling script.<name>.
        if action_type == ACTION_SCRIPT:
            entity_ids.add(f"script.{service}")

        assistant = llm_context.assistant or "conversation"
        for entity_id in sorted(entity_ids):
            if not hass.states.get(entity_id):
                # Missing entity: still block rather than call blindly.
                raise HomeAssistantError(f"Entity '{entity_id}' not found.")
            try:
                exposed = async_should_expose(hass, assistant, entity_id)
            except Exception:  # noqa: BLE001 — expose helper may be unavailable
                LOGGER.debug(
                    "Exposure check unavailable for %s; denying custom tool",
                    entity_id,
                    exc_info=True,
                )
                exposed = False
            if not exposed:
                raise HomeAssistantError(
                    f"Entity '{entity_id}' is not exposed to Assist."
                )

        service_data = dict(data)
        call_kwargs: dict[str, Any] = {
            "blocking": True,
            "context": llm_context.context,
        }
        if isinstance(target, dict) and target:
            call_kwargs["target"] = target

        # Prefer return_response when the service supports it; fall back for
        # actions that do not (e.g. light.turn_on).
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
    if chat_log.llm_api is not None:
        existing_names = {tool.name for tool in chat_log.llm_api.tools}
        # Skip duplicates so Assist tools win on name collisions.
        to_add = [tool for tool in tools if tool.name not in existing_names]
        if not to_add:
            return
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
        tools=list(tools),
    )
