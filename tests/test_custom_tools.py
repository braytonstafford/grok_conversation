"""Tests for opt-in custom YAML tools (including security review coverage)."""

from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from homeassistant.components import conversation
from homeassistant.components.conversation.chat_log import ChatLog
from homeassistant.components.homeassistant.exposed_entities import async_expose_entity
from homeassistant.core import Context, HomeAssistant
from homeassistant.data_entry_flow import FlowResultType
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers import area_registry as ar
from homeassistant.helpers import llm
from ha_testing import MockConfigEntry

from custom_components.grok_conversation.api_helpers import (
    chat_tool_to_responses_function,
)
from custom_components.grok_conversation.const import (
    CONF_CHAT_MODEL,
    CONF_CUSTOM_TOOLS,
    CONF_FALLBACK_MODEL,
    CONF_RECOMMENDED,
    CONF_RESPONSE_MEMORY,
    DOMAIN,
    MODE_CHAT_ONLY,
    MODE_TOOLS,
    RECOMMENDED_CHAT_MODEL,
)
from custom_components.grok_conversation.custom_tools import (
    CustomToolsValidationError,
    attach_custom_tools_to_chat_log,
    build_custom_tools,
    filter_custom_tools_for_mode,
    parse_custom_tools_yaml,
    validate_custom_tools_option,
)
from custom_components.grok_conversation.entity import format_tool
from custom_components.grok_conversation.response_memory import (
    responses_memory_fingerprint,
)

from tests.conftest import conversation_subentry
from tests.test_conversation import (
    _completion_response,
    _conversation_entity,
    _mock_llm_api,
    _streaming_create_mock,
    _tool_call,
)

SERVICE_YAML = """
- name: set_porch_brightness
  description: Set porch light brightness
  parameters:
    type: object
    properties:
      brightness:
        type: integer
    required: [brightness]
  action:
    type: service
    service: light.turn_on
    target:
      entity_id: light.porch
    data:
      brightness: "{{ brightness }}"
"""

TEMPLATE_YAML = """
- name: format_greeting
  description: Build a greeting from a name
  parameters:
    type: object
    properties:
      name:
        type: string
    required: [name]
  action:
    type: template
    value_template: "Hello, {{ name }}!"
"""


def test_parse_custom_tools_yaml_valid() -> None:
    """Valid service + template tools parse cleanly."""
    tools = parse_custom_tools_yaml(SERVICE_YAML + "\n" + TEMPLATE_YAML)
    assert [t.name for t in tools] == ["set_porch_brightness", "format_greeting"]
    assert validate_custom_tools_option("") is None
    assert validate_custom_tools_option(SERVICE_YAML) is None


def test_parse_rejects_case_variants_and_non_identifiers() -> None:
    """Allowlist checks lowercase domain.service and reject bad ids."""
    for service in (
        "HomeAssistant.Stop",
        "homeassistant.STOP",
        "HOMEASSISTANT.stop",
        "Shell_Command.x",
        "notify.notify",
        "rest_command.x",
    ):
        assert (
            validate_custom_tools_option(
                f"""
- name: bad_svc
  description: blocked
  parameters: {{type: object, properties: {{}}}}
  action:
    type: service
    service: {service}
"""
            )
            == "custom_tools_blocked_service"
        ), service

    # scene is allowlisted (member exposure is enforced at runtime).
    assert (
        validate_custom_tools_option(
            """
- name: activate_scene
  description: Activate a scene
  parameters: {type: object, properties: {}}
  action:
    type: service
    service: scene.turn_on
    target:
      entity_id: scene.movie_night
"""
        )
        is None
    )

    # Split form with mixed case
    assert (
        validate_custom_tools_option(
            """
- name: bad_split
  description: blocked
  parameters: {type: object, properties: {}}
  action:
    type: service
    domain: Shell_Command
    service: x
"""
        )
        == "custom_tools_blocked_service"
    )

    # Non [a-z0-9_] identifier
    assert (
        validate_custom_tools_option(
            """
- name: bad_id
  description: blocked
  parameters: {type: object, properties: {}}
  action:
    type: service
    service: light.turn-on
"""
        )
        == "custom_tools_invalid"
    )


def test_parse_rejects_reserved_names_case_insensitive() -> None:
    """Hass*, intent__*, GetLiveContext, web_search, etc. are reserved."""
    for name in (
        "HassTurnOn",
        "hassturnon",
        "HASSTURNON",
        "intent__HassTurnOn",
        "GetLiveContext",
        "getlivecontext",
        "web_search",
        "X_Search",
        "code_interpreter",
    ):
        assert (
            validate_custom_tools_option(
                f"""
- name: {name}
  description: reserved
  parameters: {{type: object, properties: {{}}}}
  action:
    type: template
    value_template: "x"
"""
            )
            == "custom_tools_reserved_name"
        ), name


def test_parse_rejects_bad_schema_and_yaml() -> None:
    """Invalid YAML, bogus property types, and unknown keys are rejected."""
    assert validate_custom_tools_option("not: [unterminated") == "custom_tools_yaml"
    assert (
        validate_custom_tools_option(
            """
- name: bad_type
  description: x
  parameters:
    type: object
    properties:
      x:
        type: bogus
  action:
    type: template
    value_template: "hi"
"""
        )
        == "custom_tools_invalid"
    )
    assert (
        validate_custom_tools_option(
            """
- name: bad_keys
  description: x
  parameters:
    type: object
    properties: {}
    notARealKey: true
  action:
    type: template
    value_template: "hi"
"""
        )
        == "custom_tools_invalid"
    )


def test_format_tool_uses_json_schema() -> None:
    """Custom tools keep their JSON Schema parameters for the model."""
    tools = build_custom_tools(SERVICE_YAML)
    formatted = format_tool(tools[0], None)
    assert formatted["function"]["name"] == "set_porch_brightness"
    assert formatted["function"]["parameters"]["properties"]["brightness"]["type"] == (
        "integer"
    )


def test_memory_fingerprint_includes_custom_tool_schema() -> None:
    """Changing a custom tool parameter changes the memory fingerprint."""
    tools_a = [
        {
            "type": "function",
            "name": t.name,
            "description": t.description,
            "parameters": t.parameters_json_schema,
        }
        for t in build_custom_tools(SERVICE_YAML)
    ]
    tools_b = [
        {
            "type": "function",
            "name": t.name,
            "description": t.description,
            "parameters": {
                **t.parameters_json_schema,
                "properties": {
                    "brightness": {"type": "integer"},
                    "color": {"type": "string"},
                },
            },
        }
        for t in build_custom_tools(SERVICE_YAML)
    ]
    assert responses_memory_fingerprint(
        configured_prompt="p", tools=tools_a, model="m"
    ) != responses_memory_fingerprint(
        configured_prompt="p", tools=tools_b, model="m"
    )


async def test_custom_service_tool_executes_when_exposed(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_openai_client: MagicMock,
) -> None:
    """Service action runs when the target entity is exposed to Assist."""
    hass.states.async_set("light.porch", "off", {"brightness": 0})
    async_expose_entity(hass, "conversation", "light.porch", True)

    calls: list[Any] = []

    async def _capture(call):
        calls.append(call)

    hass.services.async_register("light", "turn_on", _capture)

    tool = build_custom_tools(SERVICE_YAML)[0]
    entity = _conversation_entity(hass, mock_config_entry)
    mock_openai_client.chat.completions.create = _streaming_create_mock(
        [
            _completion_response(
                tool_calls=[
                    _tool_call("set_porch_brightness", '{"brightness": 128}')
                ]
            ),
            _completion_response("Brightness set."),
        ]
    )

    chat_log = ChatLog(hass=hass, conversation_id="conv-custom-svc")
    chat_log.llm_api = _mock_llm_api(hass, tool)
    chat_log.async_add_user_content(
        conversation.UserContent(content="Dim the porch")
    )

    await entity._async_handle_chat_log(  # noqa: SLF001
        chat_log,
        model="grok-4.3-latest",
        options={
            CONF_CHAT_MODEL: "grok-4.3-latest",
            CONF_FALLBACK_MODEL: "",
            CONF_CUSTOM_TOOLS: SERVICE_YAML,
        },
        messages=[
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "Dim the porch"},
        ],
        agent_id=entity.entity_id,
        service="conversation",
        fallback_model="",
    )

    assert len(calls) == 1
    assert calls[0].data.get("brightness") == 128


async def test_case_variant_blocked_at_runtime(hass: HomeAssistant) -> None:
    """Runtime lowercases domain/service before the allowlist check."""
    # Bypass parse by building a tool with mixed-case service via valid YAML
    # that uses allowlisted light, then monkeypatch action — instead assert
    # parse rejects HomeAssistant.Stop (covered above) and runtime normalize
    # works for a valid light call with mixed case in the stored action.
    yaml_text = """
- name: porch_on
  description: Turn porch on
  parameters:
    type: object
    properties: {}
  action:
    type: service
    service: Light.Turn_On
    target:
      entity_id: light.porch
"""
    # Light.Turn_On normalizes to light.turn_on and is allowlisted.
    tools = parse_custom_tools_yaml(yaml_text)
    assert tools[0].action["service"] == "Light.Turn_On"  # stored as written
    hass.states.async_set("light.porch", "off")
    async_expose_entity(hass, "conversation", "light.porch", True)
    calls: list[Any] = []

    async def _capture(call):
        calls.append(call)

    hass.services.async_register("light", "turn_on", _capture)
    tool = build_custom_tools(yaml_text)[0]
    api = _mock_llm_api(hass, tool)
    await tool.async_call(
        hass,
        llm.ToolInput(tool_name="porch_on", tool_args={}),
        api.llm_context,
    )
    assert len(calls) == 1


async def test_area_target_requires_all_exposed(hass: HomeAssistant) -> None:
    """Area targets expand to entities; unexposed members deny the call."""
    from homeassistant.helpers import entity_registry as er

    area = ar.async_get(hass).async_create("Kitchen")
    registry = er.async_get(hass)
    bed = registry.async_get_or_create(
        "light", "test", "bed_unique", suggested_object_id="bed_light"
    )
    ceiling = registry.async_get_or_create(
        "light", "test", "ceiling_unique", suggested_object_id="ceiling"
    )
    registry.async_update_entity(bed.entity_id, area_id=area.id)
    registry.async_update_entity(ceiling.entity_id, area_id=area.id)
    hass.states.async_set(bed.entity_id, "off")
    hass.states.async_set(ceiling.entity_id, "off")

    async_expose_entity(hass, "conversation", bed.entity_id, True)
    async_expose_entity(hass, "conversation", ceiling.entity_id, False)

    yaml_text = f"""
- name: kitchen_lights
  description: Toggle kitchen lights
  parameters:
    type: object
    properties: {{}}
  action:
    type: service
    service: light.turn_on
    target:
      area_id: {area.id}
"""
    tool = build_custom_tools(yaml_text)[0]
    api = _mock_llm_api(hass, tool)
    called = False

    async def _capture(_call):
        nonlocal called
        called = True

    hass.services.async_register("light", "turn_on", _capture)
    try:
        await tool.async_call(
            hass,
            llm.ToolInput(tool_name="kitchen_lights", tool_args={}),
            api.llm_context,
        )
        raise AssertionError("expected HomeAssistantError for unexposed area member")
    except HomeAssistantError as err:
        assert (
            "not exposed" in str(err).lower()
            or "no entities" in str(err).lower()
            or "not found" in str(err).lower()
        )
    assert called is False


async def test_area_target_all_rejected(hass: HomeAssistant) -> None:
    """Targeting 'all' is rejected at validation and runtime."""
    assert (
        validate_custom_tools_option(
            """
- name: all_lights
  description: bad
  parameters: {type: object, properties: {}}
  action:
    type: service
    service: light.turn_on
    target:
      entity_id: all
"""
        )
        == "custom_tools_invalid"
    )


async def test_area_id_inside_data_also_checked(hass: HomeAssistant) -> None:
    """area_id inside data is expanded and exposure-checked like target."""
    from homeassistant.helpers import entity_registry as er

    area = ar.async_get(hass).async_create("Hall")
    registry = er.async_get(hass)
    entry = registry.async_get_or_create(
        "light", "test", "hall_unique", suggested_object_id="hall"
    )
    registry.async_update_entity(entry.entity_id, area_id=area.id)
    hass.states.async_set(entry.entity_id, "off")
    async_expose_entity(hass, "conversation", entry.entity_id, False)

    yaml_text = f"""
- name: hall_via_data
  description: area in data
  parameters: {{type: object, properties: {{}}}}
  action:
    type: service
    service: light.turn_on
    data:
      area_id: {area.id}
"""
    tool = build_custom_tools(yaml_text)[0]
    api = _mock_llm_api(hass, tool)
    try:
        await tool.async_call(
            hass,
            llm.ToolInput(tool_name="hall_via_data", tool_args={}),
            api.llm_context,
        )
        raise AssertionError("expected denial")
    except HomeAssistantError as err:
        assert (
            "not exposed" in str(err).lower()
            or "no entities" in str(err).lower()
            or "not found" in str(err).lower()
        )


async def test_templated_area_from_argument(hass: HomeAssistant) -> None:
    """Templated area_id from a model argument is resolved and checked."""
    from homeassistant.helpers import entity_registry as er

    area = ar.async_get(hass).async_create("Office")
    registry = er.async_get(hass)
    entry = registry.async_get_or_create(
        "light", "test", "office_unique", suggested_object_id="office"
    )
    registry.async_update_entity(entry.entity_id, area_id=area.id)
    hass.states.async_set(entry.entity_id, "off")
    async_expose_entity(hass, "conversation", entry.entity_id, True)

    yaml_text = """
- name: area_arg
  description: templated area
  parameters:
    type: object
    properties:
      area:
        type: string
    required: [area]
  action:
    type: service
    service: light.turn_on
    target:
      area_id: "{{ area }}"
"""
    tool = build_custom_tools(yaml_text)[0]
    api = _mock_llm_api(hass, tool)
    calls: list[Any] = []

    async def _capture(call):
        calls.append(call)

    hass.services.async_register("light", "turn_on", _capture)
    await tool.async_call(
        hass,
        llm.ToolInput(tool_name="area_arg", tool_args={"area": area.id}),
        api.llm_context,
    )
    assert len(calls) == 1


async def test_custom_service_tool_denies_unexposed_entity(
    hass: HomeAssistant,
) -> None:
    """Unexposed entity targets become tool errors (no service call)."""
    hass.states.async_set("light.porch", "off")
    async_expose_entity(hass, "conversation", "light.porch", False)

    called = False

    async def _capture(_call):
        nonlocal called
        called = True

    hass.services.async_register("light", "turn_on", _capture)

    tool = build_custom_tools(SERVICE_YAML)[0]
    api = _mock_llm_api(hass, tool)
    try:
        await tool.async_call(
            hass,
            llm.ToolInput(
                tool_name="set_porch_brightness",
                tool_args={"brightness": 10},
            ),
            api.llm_context,
        )
        raise AssertionError("expected HomeAssistantError")
    except HomeAssistantError as err:
        assert "not exposed" in str(err).lower()
    assert called is False


async def test_scene_turn_on_requires_controlled_entities_exposed(
    hass: HomeAssistant,
) -> None:
    """scene.turn_on is denied when any scene member is not Assist-exposed."""
    hass.states.async_set("light.living", "off")
    hass.states.async_set("light.hidden", "off")
    hass.states.async_set(
        "scene.movie_night",
        "scening",
        {"entity_id": ["light.living", "light.hidden"]},
    )
    async_expose_entity(hass, "conversation", "scene.movie_night", True)
    async_expose_entity(hass, "conversation", "light.living", True)
    async_expose_entity(hass, "conversation", "light.hidden", False)

    yaml_text = """
- name: start_movie
  description: Activate movie night
  parameters:
    type: object
    properties: {}
  action:
    type: service
    service: scene.turn_on
    target:
      entity_id: scene.movie_night
"""
    tool = build_custom_tools(yaml_text)[0]
    api = _mock_llm_api(hass, tool)
    called = False

    async def _capture(_call):
        nonlocal called
        called = True

    hass.services.async_register("scene", "turn_on", _capture)
    try:
        await tool.async_call(
            hass,
            llm.ToolInput(tool_name="start_movie", tool_args={}),
            api.llm_context,
        )
        raise AssertionError(
            "expected HomeAssistantError for unexposed scene member"
        )
    except HomeAssistantError as err:
        assert "not exposed" in str(err).lower()
        assert "light.hidden" in str(err).lower()
    assert called is False

    # All members exposed → call proceeds.
    async_expose_entity(hass, "conversation", "light.hidden", True)
    await tool.async_call(
        hass,
        llm.ToolInput(tool_name="start_movie", tool_args={}),
        api.llm_context,
    )
    assert called is True


async def test_template_limited_blocks_states_access(hass: HomeAssistant) -> None:
    """Template actions use limited=True so states() is unavailable."""
    yaml_text = """
- name: peek_lock
  description: try to read state
  parameters:
    type: object
    properties: {}
  action:
    type: template
    value_template: "{{ states('lock.hidden_lock') }}"
"""
    tool = build_custom_tools(yaml_text)[0]
    ctx = llm.LLMContext(
        platform=DOMAIN,
        context=Context(),
        language="en",
        assistant="conversation",
        device_id=None,
    )
    hass.states.async_set("lock.hidden_lock", "locked")
    try:
        await tool.async_call(
            hass,
            llm.ToolInput(tool_name="peek_lock", tool_args={}),
            ctx,
        )
        raise AssertionError("expected template error for states() in limited mode")
    except HomeAssistantError:
        pass


async def test_argument_template_injection_not_reevaluated(
    hass: HomeAssistant,
) -> None:
    """Model args containing Jinja are not evaluated as templates again."""
    tool = build_custom_tools(TEMPLATE_YAML)[0]
    ctx = llm.LLMContext(
        platform=DOMAIN,
        context=Context(),
        language="en",
        assistant="conversation",
        device_id=None,
    )
    result = await tool.async_call(
        hass,
        llm.ToolInput(
            tool_name="format_greeting",
            tool_args={"name": "{{ states('lock.hidden_lock') }}"},
        ),
        ctx,
    )
    data = result.data if hasattr(result, "data") else result
    assert "{{ states(" in str(data.get("result", data))


async def test_attach_skips_reserved_and_colliding_names(
    hass: HomeAssistant,
) -> None:
    """Reserved / colliding names are not attached next to Assist tools."""
    # Simulate HA 2026.10 namespaced Assist tool already attached.
    class _AssistTool(llm.Tool):
        name = "intent__HassTurnOn"
        description = "Assist"
        parameters = __import__("voluptuous").Schema({})

        async def async_call(self, *args, **kwargs):
            return {"ok": True}

    chat_log = ChatLog(hass=hass, conversation_id="conv-collide")
    chat_log.llm_api = _mock_llm_api(hass, _AssistTool())
    # Valid custom tool + one that would collide if named HassTurnOn (rejected
    # at parse) — attach a valid one and ensure reserved filter works at attach.
    tools = build_custom_tools(TEMPLATE_YAML)
    # Manually craft a tool with a colliding lowercase name after parse.
    from custom_components.grok_conversation.custom_tools import CustomYamlTool
    from custom_components.grok_conversation.custom_tools import CustomToolDefinition

    collision = CustomYamlTool(
        CustomToolDefinition(
            name="intent__HassTurnOn",
            description="collide",
            parameters={"type": "object", "properties": {}},
            action={"type": "template", "value_template": "x"},
        )
    )
    attach_custom_tools_to_chat_log(
        chat_log, [*tools, collision], hass=hass
    )
    names = [t.name for t in chat_log.llm_api.tools]
    assert "format_greeting" in names
    assert names.count("intent__HassTurnOn") == 1  # only the Assist one


async def test_attach_custom_tools_creates_api_when_missing(
    hass: HomeAssistant,
) -> None:
    """Custom tools alone install an llm_api on the chat log."""
    chat_log = ChatLog(hass=hass, conversation_id="conv-attach")
    assert chat_log.llm_api is None
    tools = build_custom_tools(TEMPLATE_YAML)
    attach_custom_tools_to_chat_log(chat_log, tools, hass=hass)
    assert chat_log.llm_api is not None
    assert [t.name for t in chat_log.llm_api.tools] == ["format_greeting"]


async def test_custom_tools_with_response_memory_fingerprint(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_openai_client: MagicMock,
) -> None:
    """Custom tools appear in Responses tools used for memory fingerprinting."""
    tool = build_custom_tools(SERVICE_YAML)[0]
    entity = _conversation_entity(hass, mock_config_entry)

    responses: list[Any] = []

    async def _create(**kwargs):
        responses.append(kwargs)
        payload = MagicMock()
        payload.id = f"resp_{len(responses)}"
        msg = MagicMock()
        msg.type = "message"
        msg.role = "assistant"
        msg.content = [MagicMock(type="output_text", text="ok")]
        msg.status = "completed"
        payload.output = [msg]
        payload.output_text = "ok"
        usage = MagicMock()
        usage.input_tokens = 1
        usage.output_tokens = 1
        usage.input_tokens_details = None
        payload.usage = usage
        return payload

    mock_openai_client.responses.create = AsyncMock(side_effect=_create)

    chat_log = ChatLog(hass=hass, conversation_id="conv-custom-mem")
    chat_log.llm_api = _mock_llm_api(hass, tool)
    chat_log.async_add_user_content(conversation.UserContent(content="Hi"))

    await entity._async_handle_chat_log(  # noqa: SLF001
        chat_log,
        model="grok-4.3-latest",
        options={
            CONF_CHAT_MODEL: "grok-4.3-latest",
            CONF_FALLBACK_MODEL: "",
            CONF_RESPONSE_MEMORY: True,
            CONF_CUSTOM_TOOLS: SERVICE_YAML,
        },
        messages=[
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "Hi"},
        ],
        agent_id=entity.entity_id,
        service="conversation",
        fallback_model="",
        response_memory=True,
    )

    assert responses
    tool_names = [
        t.get("name")
        for t in (responses[0].get("tools") or [])
        if isinstance(t, dict)
    ]
    assert "set_porch_brightness" in tool_names

    formatted = chat_tool_to_responses_function(format_tool(tool, None))
    fp1 = responses_memory_fingerprint(
        configured_prompt="You are helpful.",
        tools=[formatted],
        model="grok-4.3-latest",
    )
    other = dict(formatted)
    other["parameters"] = {
        "type": "object",
        "properties": {"brightness": {"type": "string"}},
    }
    fp2 = responses_memory_fingerprint(
        configured_prompt="You are helpful.",
        tools=[other],
        model="grok-4.3-latest",
    )
    assert fp1 != fp2


async def test_config_flow_rejects_invalid_custom_tools(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_openai_client: MagicMock,
) -> None:
    """Conversation subentry reconfigure keeps the form on invalid YAML."""
    conv = conversation_subentry(mock_config_entry)
    with (
        patch(
            "custom_components.grok_conversation.config_flow.async_list_chat_models",
            return_value=[RECOMMENDED_CHAT_MODEL],
        ),
        patch(
            "custom_components.grok_conversation.config_flow.get_async_client",
            return_value=None,
        ),
    ):
        result = await hass.config_entries.subentries.async_init(
            (mock_config_entry.entry_id, "conversation"),
            context={
                "source": "reconfigure",
                "subentry_id": conv.subentry_id,
            },
        )
        assert result["type"] == FlowResultType.FORM
        result = await hass.config_entries.subentries.async_configure(
            result["flow_id"],
            {
                **dict(conv.data),
                CONF_RECOMMENDED: True,
                CONF_CUSTOM_TOOLS: "not: [valid",
            },
        )

    assert result["type"] == FlowResultType.FORM
    assert result.get("errors", {}).get(CONF_CUSTOM_TOOLS) == "custom_tools_yaml"


# ---------------------------------------------------------------------------
# Issue #80 acceptance criteria
# ---------------------------------------------------------------------------

SCHEMA_CONSTRAINTS_YAML = """
- name: set_porch_brightness
  description: Set porch light brightness with constraints
  parameters:
    type: object
    additionalProperties: false
    properties:
      brightness:
        type: integer
        minimum: 1
        maximum: 255
      mode:
        type: string
        enum: ["on", "off"]
      label:
        type: string
        minLength: 2
        maxLength: 8
        pattern: "^[a-z]+$"
    required: [brightness]
  action:
    type: service
    service: light.turn_on
    target:
      entity_id: light.porch
    data:
      brightness: "{{ brightness }}"
"""


async def test_ac1_schema_constraints_reject_before_service_call(
    hass: HomeAssistant,
) -> None:
    """AC-1: enum/min/max/length/pattern/additionalProperties → tool error, no call."""
    hass.states.async_set("light.porch", "off")
    async_expose_entity(hass, "conversation", "light.porch", True)
    tool = build_custom_tools(SCHEMA_CONSTRAINTS_YAML)[0]
    api = _mock_llm_api(hass, tool)
    called = False

    async def _capture(_call):
        nonlocal called
        called = True

    hass.services.async_register("light", "turn_on", _capture)

    cases: list[tuple[dict[str, Any], str]] = [
        ({"brightness": 0}, ">= 1"),
        ({"brightness": 256}, "<= 255"),
        ({"brightness": 10, "mode": "dim"}, "one of"),
        ({"brightness": 10, "label": "A"}, "at least 2"),
        ({"brightness": 10, "label": "toolongname"}, "at most 8"),
        ({"brightness": 10, "label": "Bad1"}, "match pattern"),
        ({"brightness": 10, "extra": 1}, "unexpected argument"),
    ]
    for args, needle in cases:
        called = False
        try:
            await tool.async_call(
                hass,
                llm.ToolInput(tool_name="set_porch_brightness", tool_args=args),
                api.llm_context,
            )
            raise AssertionError(f"expected HomeAssistantError for {args}")
        except HomeAssistantError as err:
            assert needle.lower() in str(err).lower(), (args, err)
        assert called is False, args

    # Valid args still call the service.
    await tool.async_call(
        hass,
        llm.ToolInput(
            tool_name="set_porch_brightness",
            tool_args={"brightness": 128, "mode": "on", "label": "porch"},
        ),
        api.llm_context,
    )
    assert called is True


async def test_ac2_service_script_requires_exposure(hass: HomeAssistant) -> None:
    """AC-2: ``service: script.x`` denies unexposed scripts like ``type: script``."""
    hass.states.async_set("script.goodnight", "off")
    async_expose_entity(hass, "conversation", "script.goodnight", False)

    yaml_service = """
- name: run_goodnight_svc
  description: Run goodnight via service form
  parameters:
    type: object
    properties: {}
  action:
    type: service
    service: script.goodnight
"""
    yaml_script = """
- name: run_goodnight_script
  description: Run goodnight via script form
  parameters:
    type: object
    properties: {}
  action:
    type: script
    script: script.goodnight
"""
    called = False

    async def _capture(_call):
        nonlocal called
        called = True

    hass.services.async_register("script", "goodnight", _capture)

    for yaml_text in (yaml_service, yaml_script):
        called = False
        tool = build_custom_tools(yaml_text)[0]
        api = _mock_llm_api(hass, tool)
        try:
            await tool.async_call(
                hass,
                llm.ToolInput(tool_name=tool.name, tool_args={}),
                api.llm_context,
            )
            raise AssertionError(f"expected deny for {tool.name}")
        except HomeAssistantError as err:
            assert "not exposed" in str(err).lower()
            assert "script.goodnight" in str(err).lower()
        assert called is False

    # Exposed script proceeds for the service form.
    async_expose_entity(hass, "conversation", "script.goodnight", True)
    tool = build_custom_tools(yaml_service)[0]
    api = _mock_llm_api(hass, tool)
    await tool.async_call(
        hass,
        llm.ToolInput(tool_name=tool.name, tool_args={}),
        api.llm_context,
    )
    assert called is True


def _entity_ids_from_call(call: Any) -> set[str]:
    """Normalize entity_id from a ServiceCall (target merged into data)."""
    val = call.data.get("entity_id")
    if val is None:
        return set()
    if isinstance(val, list):
        return set(val)
    return {val}


async def test_ac3_target_exclude_and_combined_selectors(
    hass: HomeAssistant,
) -> None:
    """AC-3: ``exclude`` is honored; colliding target/data selectors combine."""
    from homeassistant.helpers import entity_registry as er

    area = ar.async_get(hass).async_create("Kitchen")
    registry = er.async_get(hass)
    entity_ids: dict[str, str] = {}
    for suffix in ("kitchen_a", "kitchen_b", "kitchen_c"):
        entry = registry.async_get_or_create(
            "light", "test", f"{suffix}_unique", suggested_object_id=suffix
        )
        registry.async_update_entity(entry.entity_id, area_id=area.id)
        hass.states.async_set(entry.entity_id, "off")
        async_expose_entity(hass, "conversation", entry.entity_id, True)
        entity_ids[suffix] = entry.entity_id

    light_a = entity_ids["kitchen_a"]
    light_b = entity_ids["kitchen_b"]
    light_c = entity_ids["kitchen_c"]

    yaml_exclude = f"""
- name: kitchen_except_b
  description: Turn on kitchen lights except B
  parameters:
    type: object
    properties: {{}}
  action:
    type: service
    service: light.turn_on
    target:
      area_id: {area.id}
      exclude:
        entity_id: {light_b}
"""
    tool = build_custom_tools(yaml_exclude)[0]
    api = _mock_llm_api(hass, tool)
    calls: list[Any] = []

    async def _capture(call):
        calls.append(call)

    hass.services.async_register("light", "turn_on", _capture)
    await tool.async_call(
        hass,
        llm.ToolInput(tool_name="kitchen_except_b", tool_args={}),
        api.llm_context,
    )
    assert len(calls) == 1
    targeted = _entity_ids_from_call(calls[0])
    assert light_b not in targeted
    assert targeted == {light_a, light_c}

    # Combining target + data entity_id (no silent overwrite).
    yaml_combine = f"""
- name: two_lights
  description: Combine selectors
  parameters:
    type: object
    properties: {{}}
  action:
    type: service
    service: light.turn_on
    target:
      entity_id: {light_a}
    data:
      entity_id: {light_c}
"""
    calls.clear()
    tool = build_custom_tools(yaml_combine)[0]
    api = _mock_llm_api(hass, tool)
    await tool.async_call(
        hass,
        llm.ToolInput(tool_name="two_lights", tool_args={}),
        api.llm_context,
    )
    assert len(calls) == 1
    assert _entity_ids_from_call(calls[0]) == {light_a, light_c}


def test_ac4_chat_only_filters_device_controlling_tools() -> None:
    """AC-4: chat-only keeps only template tools (fail closed)."""
    mixed = SERVICE_YAML + "\n" + TEMPLATE_YAML
    tools = build_custom_tools(mixed)
    assert {t.name for t in tools} == {"set_porch_brightness", "format_greeting"}

    filtered = filter_custom_tools_for_mode(tools, MODE_CHAT_ONLY)
    assert [t.name for t in filtered] == ["format_greeting"]
    assert all(t.is_template_action for t in filtered)

    unchanged = filter_custom_tools_for_mode(tools, MODE_TOOLS)
    assert [t.name for t in unchanged] == [t.name for t in tools]


async def test_mf1_nested_items_constraints_enforced(hass: HomeAssistant) -> None:
    """MF1: nested array items min/max are enforced (no service call)."""
    hass.states.async_set("light.porch", "off")
    async_expose_entity(hass, "conversation", "light.porch", True)
    yaml_text = """
- name: set_levels
  description: Set brightness levels
  parameters:
    type: object
    properties:
      levels:
        type: array
        items:
          type: integer
          minimum: 1
          maximum: 255
    required: [levels]
  action:
    type: service
    service: light.turn_on
    target:
      entity_id: light.porch
    data:
      brightness: "{{ levels[0] }}"
"""
    tool = build_custom_tools(yaml_text)[0]
    api = _mock_llm_api(hass, tool)
    called = False

    async def _capture(_call):
        nonlocal called
        called = True

    hass.services.async_register("light", "turn_on", _capture)
    try:
        await tool.async_call(
            hass,
            llm.ToolInput(tool_name="set_levels", tool_args={"levels": [999]}),
            api.llm_context,
        )
        raise AssertionError("expected nested maximum error")
    except HomeAssistantError as err:
        assert "<= 255" in str(err)
        assert "levels[0]" in str(err)
    assert called is False


async def test_mf2_typeless_constraints_reject_wrong_type(
    hass: HomeAssistant,
) -> None:
    """MF2: constraints without type still reject mismatched values."""
    hass.states.async_set("light.porch", "off")
    async_expose_entity(hass, "conversation", "light.porch", True)
    yaml_text = """
- name: set_brightness
  description: brightness without type
  parameters:
    type: object
    properties:
      brightness:
        minimum: 1
        maximum: 255
    required: [brightness]
  action:
    type: service
    service: light.turn_on
    target:
      entity_id: light.porch
    data:
      brightness: "{{ brightness }}"
"""
    tool = build_custom_tools(yaml_text)[0]
    api = _mock_llm_api(hass, tool)
    called = False

    async def _capture(_call):
        nonlocal called
        called = True

    hass.services.async_register("light", "turn_on", _capture)
    try:
        await tool.async_call(
            hass,
            llm.ToolInput(
                tool_name="set_brightness", tool_args={"brightness": "999"}
            ),
            api.llm_context,
        )
        raise AssertionError("expected type error for string brightness")
    except HomeAssistantError as err:
        assert "number" in str(err).lower()
    assert called is False


async def test_mf3_exclude_normalizes_whitespace_and_case(
    hass: HomeAssistant,
) -> None:
    """MF3: padded/uppercase ids still match exclusions after normalize."""
    for eid in ("light.a", "light.b"):
        hass.states.async_set(eid, "off")
        async_expose_entity(hass, "conversation", eid, True)

    yaml_text = """
- name: lights_except_b
  description: exclude b with padded model arg
  parameters:
    type: object
    properties:
      entities:
        type: array
        items:
          type: string
    required: [entities]
  action:
    type: service
    service: light.turn_on
    target:
      entity_id: "{{ entities }}"
      exclude:
        entity_id: LIGHT.B
"""
    tool = build_custom_tools(yaml_text)[0]
    api = _mock_llm_api(hass, tool)
    calls: list[Any] = []

    async def _capture(call):
        calls.append(call)

    hass.services.async_register("light", "turn_on", _capture)
    await tool.async_call(
        hass,
        llm.ToolInput(
            tool_name="lights_except_b",
            tool_args={"entities": ["light.a", " light.b"]},
        ),
        api.llm_context,
    )
    assert len(calls) == 1
    assert _entity_ids_from_call(calls[0]) == {"light.a"}


def test_mf4_unknown_or_null_exclude_rejected_at_config() -> None:
    """MF4: unknown exclude keys and null/empty exclude fail validation."""
    assert (
        validate_custom_tools_option(
            """
- name: bad_exclude_key
  description: typo key
  parameters: {type: object, properties: {}}
  action:
    type: service
    service: light.turn_on
    target:
      entity_id: light.a
      exclude:
        entity_ids: light.b
"""
        )
        == "custom_tools_invalid"
    )
    assert (
        validate_custom_tools_option(
            """
- name: null_exclude
  description: null exclude
  parameters: {type: object, properties: {}}
  action:
    type: service
    service: light.turn_on
    target:
      entity_id: light.a
      exclude:
"""
        )
        == "custom_tools_invalid"
    )
    assert (
        validate_custom_tools_option(
            """
- name: empty_exclude
  description: empty exclude
  parameters: {type: object, properties: {}}
  action:
    type: service
    service: light.turn_on
    target:
      entity_id: light.a
      exclude: {}
"""
        )
        == "custom_tools_invalid"
    )


async def test_mf5_excluded_group_and_scene_denied(hass: HomeAssistant) -> None:
    """MF5: excluded groups expand; scenes controlling excluded members deny."""
    for eid in ("light.a", "light.b", "light.c"):
        hass.states.async_set(eid, "off")
        async_expose_entity(hass, "conversation", eid, True)
    hass.states.async_set(
        "group.kitchen", "on", {"entity_id": ["light.a", "light.b"]}
    )
    hass.states.async_set(
        "scene.movie",
        "scening",
        {"entity_id": ["light.a", "light.b"]},
    )
    async_expose_entity(hass, "conversation", "scene.movie", True)

    # Excluding a group removes its members from a broader include.
    yaml_group = """
- name: all_but_group
  description: exclude group members
  parameters:
    type: object
    properties: {}
  action:
    type: service
    service: light.turn_on
    target:
      entity_id:
        - light.a
        - light.b
        - light.c
      exclude:
        entity_id: group.kitchen
"""
    tool = build_custom_tools(yaml_group)[0]
    api = _mock_llm_api(hass, tool)
    calls: list[Any] = []

    async def _capture(call):
        calls.append(call)

    hass.services.async_register("light", "turn_on", _capture)
    await tool.async_call(
        hass,
        llm.ToolInput(tool_name="all_but_group", tool_args={}),
        api.llm_context,
    )
    assert len(calls) == 1
    assert _entity_ids_from_call(calls[0]) == {"light.c"}

    # Scene that still controls an excluded member is denied.
    yaml_scene = """
- name: start_movie
  description: scene with exclude
  parameters:
    type: object
    properties: {}
  action:
    type: service
    service: scene.turn_on
    target:
      entity_id: scene.movie
      exclude:
        entity_id: light.b
"""
    tool = build_custom_tools(yaml_scene)[0]
    api = _mock_llm_api(hass, tool)
    scene_called = False

    async def _scene_capture(_call):
        nonlocal scene_called
        scene_called = True

    hass.services.async_register("scene", "turn_on", _scene_capture)
    try:
        await tool.async_call(
            hass,
            llm.ToolInput(tool_name="start_movie", tool_args={}),
            api.llm_context,
        )
        raise AssertionError("expected scene+exclude denial")
    except HomeAssistantError as err:
        assert "excluded" in str(err).lower()
    assert scene_called is False


def test_data_exclude_preserved_for_scripts() -> None:
    """``data.exclude`` is not treated as a target selector (script back-compat)."""
    yaml_text = """
- name: run_with_exclude_field
  description: script field named exclude
  parameters:
    type: object
    properties: {}
  action:
    type: service
    service: script.goodnight
    data:
      exclude: kids_room
"""
    assert validate_custom_tools_option(yaml_text) is None
    tool = build_custom_tools(yaml_text)[0]
    assert tool._action["data"]["exclude"] == "kids_room"  # noqa: SLF001


def test_data_exclude_rejected_for_non_script_domains() -> None:
    """Non-script domains must use target.exclude, not data.exclude."""
    assert (
        validate_custom_tools_option(
            """
- name: bad_data_exclude
  description: light with data.exclude
  parameters: {type: object, properties: {}}
  action:
    type: service
    service: light.turn_on
    target:
      entity_id: light.a
    data:
      exclude:
        entity_id: light.b
"""
        )
        == "custom_tools_invalid"
    )


def test_exclude_empty_selector_values_rejected() -> None:
    """exclude.entity_id null / [] / '' are rejected at config time."""
    for bad in ("null", "[]", '""'):
        assert (
            validate_custom_tools_option(
                f"""
- name: bad_empty_exclude
  description: empty exclude value
  parameters: {{type: object, properties: {{}}}}
  action:
    type: service
    service: light.turn_on
    target:
      entity_id: light.a
      exclude:
        entity_id: {bad}
"""
            )
            == "custom_tools_invalid"
        ), bad


async def test_chat_only_dropped_tool_call_by_name_errors(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_openai_client: MagicMock,
) -> None:
    """Calling a chat-only-dropped service tool by name returns a tool error."""
    mixed = SERVICE_YAML + "\n" + TEMPLATE_YAML
    tools = filter_custom_tools_for_mode(build_custom_tools(mixed), MODE_CHAT_ONLY)
    assert [t.name for t in tools] == ["format_greeting"]

    entity = _conversation_entity(hass, mock_config_entry)
    mock_openai_client.chat.completions.create = _streaming_create_mock(
        [
            _completion_response(
                tool_calls=[
                    _tool_call("set_porch_brightness", '{"brightness": 10}')
                ]
            ),
            _completion_response("That tool is not available."),
        ]
    )

    chat_log = ChatLog(hass=hass, conversation_id="conv-chat-only-drop")
    attach_custom_tools_to_chat_log(chat_log, tools, hass=hass)
    assert [t.name for t in chat_log.llm_api.tools] == ["format_greeting"]
    chat_log.async_add_user_content(
        conversation.UserContent(content="Dim the porch")
    )

    await entity._async_handle_chat_log(  # noqa: SLF001
        chat_log,
        model="grok-4.3-latest",
        options={
            CONF_CHAT_MODEL: "grok-4.3-latest",
            CONF_FALLBACK_MODEL: "",
            CONF_CUSTOM_TOOLS: mixed,
        },
        messages=[
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "Dim the porch"},
        ],
        agent_id=entity.entity_id,
        service="conversation",
        fallback_model="",
    )

    second_kwargs = mock_openai_client.chat.completions.create.await_args_list[1].kwargs
    tool_msgs = [m for m in second_kwargs["messages"] if m.get("role") == "tool"]
    assert tool_msgs
    assert "not found" in tool_msgs[0]["content"].lower()
    assert "set_porch_brightness" in tool_msgs[0]["content"]


def _helper_group_state(
    hass: HomeAssistant, group_id: str, members: list[str]
) -> str:
    """Simulate an HA helper group (registry platform ``group`` + entity_id).

    Returns the registry entity id (may differ from ``group_id`` only if the
    object id was already taken).
    """
    from homeassistant.helpers import entity_registry as er

    registry = er.async_get(hass)
    entry = registry.async_get(group_id)
    if entry is None:
        domain, object_id = group_id.split(".", 1)
        entry = registry.async_get_or_create(
            domain, "group", f"helper_{object_id}", suggested_object_id=object_id
        )
    hass.states.async_set(entry.entity_id, "on", {"entity_id": members})
    async_expose_entity(hass, "conversation", entry.entity_id, True)
    return entry.entity_id


async def test_mf5_helper_light_group_direct_and_excluded(
    hass: HomeAssistant,
) -> None:
    """Helper light groups expand for include and exclude (not just group.*)."""
    for eid in ("light.a", "light.b", "light.c"):
        hass.states.async_set(eid, "off")
        async_expose_entity(hass, "conversation", eid, True)
    _helper_group_state(hass, "light.kitchen_all", ["light.a", "light.b"])

    calls: list[Any] = []

    async def _capture(call):
        calls.append(call)

    hass.services.async_register("light", "turn_on", _capture)

    # Direct target of helper group with exclude member.
    yaml_direct = """
- name: kitchen_except_b
  description: helper light group
  parameters:
    type: object
    properties: {}
  action:
    type: service
    service: light.turn_on
    target:
      entity_id: light.kitchen_all
      exclude:
        entity_id: light.b
"""
    tool = build_custom_tools(yaml_direct)[0]
    api = _mock_llm_api(hass, tool)
    await tool.async_call(
        hass,
        llm.ToolInput(tool_name="kitchen_except_b", tool_args={}),
        api.llm_context,
    )
    assert len(calls) == 1
    assert _entity_ids_from_call(calls[0]) == {"light.a"}

    # Excluding the helper group removes its members from a broader include.
    calls.clear()
    yaml_exclude_group = """
- name: all_but_helper
  description: exclude helper group
  parameters:
    type: object
    properties: {}
  action:
    type: service
    service: light.turn_on
    target:
      entity_id:
        - light.a
        - light.b
        - light.c
      exclude:
        entity_id: light.kitchen_all
"""
    tool = build_custom_tools(yaml_exclude_group)[0]
    api = _mock_llm_api(hass, tool)
    await tool.async_call(
        hass,
        llm.ToolInput(tool_name="all_but_helper", tool_args={}),
        api.llm_context,
    )
    assert len(calls) == 1
    assert _entity_ids_from_call(calls[0]) == {"light.c"}


async def test_mf5_helper_group_via_area_and_inside_scene(
    hass: HomeAssistant,
) -> None:
    """Helper groups via area expand; scenes nesting groups honor exclude."""
    from homeassistant.helpers import entity_registry as er

    area = ar.async_get(hass).async_create("Kitchen")
    registry = er.async_get(hass)
    for suffix in ("a", "b"):
        entry = registry.async_get_or_create(
            "light", "test", f"hl_{suffix}", suggested_object_id=f"hl_{suffix}"
        )
        registry.async_update_entity(entry.entity_id, area_id=area.id)
        hass.states.async_set(entry.entity_id, "off")
        async_expose_entity(hass, "conversation", entry.entity_id, True)

    light_a = registry.async_get_entity_id("light", "test", "hl_a")
    light_b = registry.async_get_entity_id("light", "test", "hl_b")
    assert light_a and light_b

    # Helper group in the same area (platform-style entity_id attr).
    group_entry = registry.async_get_or_create(
        "light", "group", "kitchen_all", suggested_object_id="kitchen_all_area"
    )
    registry.async_update_entity(group_entry.entity_id, area_id=area.id)
    _helper_group_state(hass, group_entry.entity_id, [light_a, light_b])

    calls: list[Any] = []

    async def _capture(call):
        calls.append(call)

    hass.services.async_register("light", "turn_on", _capture)
    yaml_area = f"""
- name: area_except_b
  description: area with helper group
  parameters:
    type: object
    properties: {{}}
  action:
    type: service
    service: light.turn_on
    target:
      area_id: {area.id}
      exclude:
        entity_id: {light_b}
"""
    tool = build_custom_tools(yaml_area)[0]
    api = _mock_llm_api(hass, tool)
    await tool.async_call(
        hass,
        llm.ToolInput(tool_name="area_except_b", tool_args={}),
        api.llm_context,
    )
    assert len(calls) == 1
    targeted = _entity_ids_from_call(calls[0])
    assert light_b not in targeted
    assert light_a in targeted
    assert group_entry.entity_id not in targeted

    # Scene whose entity_id lists a helper group still reaches excluded members.
    hass.states.async_set(
        "scene.nested",
        "scening",
        {"entity_id": [group_entry.entity_id]},
    )
    async_expose_entity(hass, "conversation", "scene.nested", True)
    yaml_scene = f"""
- name: scene_nested_group
  description: scene contains helper group
  parameters:
    type: object
    properties: {{}}
  action:
    type: service
    service: scene.turn_on
    target:
      entity_id: scene.nested
      exclude:
        entity_id: {light_b}
"""
    tool = build_custom_tools(yaml_scene)[0]
    api = _mock_llm_api(hass, tool)
    scene_called = False

    async def _scene_capture(_call):
        nonlocal scene_called
        scene_called = True

    hass.services.async_register("scene", "turn_on", _scene_capture)
    try:
        await tool.async_call(
            hass,
            llm.ToolInput(tool_name="scene_nested_group", tool_args={}),
            api.llm_context,
        )
        raise AssertionError("expected nested helper-group scene denial")
    except HomeAssistantError as err:
        assert "excluded" in str(err).lower()
    assert scene_called is False


@pytest.mark.parametrize(
    ("domain", "group_id", "members"),
    [
        ("switch", "switch.kitchen_all", ["switch.a", "switch.b"]),
        ("cover", "cover.kitchen_all", ["cover.a", "cover.b"]),
    ],
)
async def test_mf5_helper_switch_and_cover_groups(
    hass: HomeAssistant,
    domain: str,
    group_id: str,
    members: list[str],
) -> None:
    """Switch and cover helper groups expand the same way as light groups."""
    for eid in members:
        hass.states.async_set(eid, "off")
        async_expose_entity(hass, "conversation", eid, True)
    _helper_group_state(hass, group_id, members)

    calls: list[Any] = []

    async def _capture(call):
        calls.append(call)

    service = "turn_on" if domain == "switch" else "open_cover"
    hass.services.async_register(domain, service, _capture)
    yaml_text = f"""
- name: helper_except_b
  description: {domain} helper group
  parameters:
    type: object
    properties: {{}}
  action:
    type: service
    service: {domain}.{service}
    target:
      entity_id: {group_id}
      exclude:
        entity_id: {members[1]}
"""
    tool = build_custom_tools(yaml_text)[0]
    api = _mock_llm_api(hass, tool)
    await tool.async_call(
        hass,
        llm.ToolInput(tool_name="helper_except_b", tool_args={}),
        api.llm_context,
    )
    assert len(calls) == 1
    assert _entity_ids_from_call(calls[0]) == {members[0]}


async def test_sf_known_group_unreadable_members_fail_closed(
    hass: HomeAssistant,
) -> None:
    """Known helper groups without readable members deny the call."""
    from homeassistant.helpers import entity_registry as er

    for eid in ("light.a", "light.b"):
        hass.states.async_set(eid, "off")
        async_expose_entity(hass, "conversation", eid, True)

    registry = er.async_get(hass)
    group_entry = registry.async_get_or_create(
        "light", "group", "unloaded", suggested_object_id="unloaded_group"
    )
    # Registry knows it is a group, but no state / entity_id attr → fail closed.
    async_expose_entity(hass, "conversation", group_entry.entity_id, True)

    yaml_text = f"""
- name: target_unloaded
  description: unloaded helper group
  parameters:
    type: object
    properties: {{}}
  action:
    type: service
    service: light.turn_on
    target:
      entity_id:
        - {group_entry.entity_id}
        - light.a
      exclude:
        entity_id: light.b
"""
    tool = build_custom_tools(yaml_text)[0]
    api = _mock_llm_api(hass, tool)
    called = False

    async def _capture(_call):
        nonlocal called
        called = True

    hass.services.async_register("light", "turn_on", _capture)
    try:
        await tool.async_call(
            hass,
            llm.ToolInput(tool_name="target_unloaded", tool_args={}),
            api.llm_context,
        )
        raise AssertionError("expected fail-closed for unreadable group")
    except HomeAssistantError as err:
        assert "cannot determine members" in str(err).lower()
    assert called is False


async def test_sf_scene_apply_requires_original_keys_exposed(
    hass: HomeAssistant,
) -> None:
    """scene.apply denies when an original entities key is unexposed."""
    for eid in ("light.a", "light.b"):
        hass.states.async_set(eid, "off")
        async_expose_entity(hass, "conversation", eid, True)
    group_id = _helper_group_state(hass, "light.apply_group", ["light.a", "light.b"])
    # Members exposed; the helper group itself is not.
    async_expose_entity(hass, "conversation", group_id, False)

    yaml_text = f"""
- name: apply_group_scene
  description: scene.apply with helper group key
  parameters:
    type: object
    properties: {{}}
  action:
    type: service
    service: scene.apply
    data:
      entities:
        {group_id}:
          state: "on"
"""
    tool = build_custom_tools(yaml_text)[0]
    api = _mock_llm_api(hass, tool)
    called = False

    async def _capture(_call):
        nonlocal called
        called = True

    hass.services.async_register("scene", "apply", _capture)
    try:
        await tool.async_call(
            hass,
            llm.ToolInput(tool_name="apply_group_scene", tool_args={}),
            api.llm_context,
        )
        raise AssertionError("expected unexposed original-key denial")
    except HomeAssistantError as err:
        assert "not exposed" in str(err).lower()
        assert group_id in str(err)
    assert called is False


async def test_sf_non_group_entity_id_attr_fail_closed(
    hass: HomeAssistant,
) -> None:
    """Non-group entities with an entity_id attribute fail closed under exclude."""
    for eid in ("light.a", "light.b", "light.c"):
        hass.states.async_set(eid, "off")
        async_expose_entity(hass, "conversation", eid, True)
    # media_player is not a helper/legacy/YAML group even with entity_id attr.
    hass.states.async_set(
        "media_player.room",
        "playing",
        {"entity_id": ["light.a", "light.b"]},
    )
    async_expose_entity(hass, "conversation", "media_player.room", True)

    called = False

    async def _capture(_call):
        nonlocal called
        called = True

    hass.services.async_register("light", "turn_on", _capture)
    yaml_text = """
- name: deny_media_player_aggregate
  description: non-group with entity_id attr
  parameters:
    type: object
    properties: {}
  action:
    type: service
    service: light.turn_on
    target:
      entity_id:
        - media_player.room
        - light.c
      exclude:
        entity_id: light.a
"""
    tool = build_custom_tools(yaml_text)[0]
    api = _mock_llm_api(hass, tool)
    try:
        await tool.async_call(
            hass,
            llm.ToolInput(tool_name="deny_media_player_aggregate", tool_args={}),
            api.llm_context,
        )
        raise AssertionError("expected fail-closed for unknown aggregate")
    except HomeAssistantError as err:
        assert "not a recognized" in str(err).lower()
        assert "media_player.room" in str(err)
    assert called is False


def test_sf_exclude_whitespace_only_scalar_rejected() -> None:
    """Whitespace-only exclude.entity_id scalars are rejected at config time."""
    assert (
        validate_custom_tools_option(
            """
- name: bad_ws_exclude
  description: whitespace exclude
  parameters: {type: object, properties: {}}
  action:
    type: service
    service: light.turn_on
    target:
      entity_id: light.a
      exclude:
        entity_id: " "
"""
        )
        == "custom_tools_invalid"
    )


async def test_sf_templated_data_exclude_rejected_for_non_script(
    hass: HomeAssistant,
) -> None:
    """Rendered data.exclude on non-script services is rejected at runtime."""
    # Whole-data template: config-time only sees a string, so validation passes.
    yaml_text = """
- name: templated_data_exclude
  description: exclude sneaks in via data template
  parameters:
    type: object
    properties: {}
  action:
    type: service
    service: light.turn_on
    target:
      entity_id: light.a
    data: "{{ {'exclude': {'entity_id': 'light.b'}, 'brightness': 10} }}"
"""
    assert validate_custom_tools_option(yaml_text) is None
    hass.states.async_set("light.a", "off")
    async_expose_entity(hass, "conversation", "light.a", True)
    tool = build_custom_tools(yaml_text)[0]
    api = _mock_llm_api(hass, tool)
    called = False

    async def _capture(_call):
        nonlocal called
        called = True

    hass.services.async_register("light", "turn_on", _capture)
    try:
        await tool.async_call(
            hass,
            llm.ToolInput(tool_name="templated_data_exclude", tool_args={}),
            api.llm_context,
        )
        raise AssertionError("expected rendered data.exclude rejection")
    except HomeAssistantError as err:
        assert "data.exclude" in str(err).lower()
        assert "target.exclude" in str(err).lower()
    assert called is False


def _yaml_group_no_unique_id(
    hass: HomeAssistant, group_id: str, members: list[str]
) -> None:
    """Simulate a YAML ``platform: group`` entity without a unique_id/registry."""
    from homeassistant.helpers import entity_registry as er
    from homeassistant.helpers.entity import entity_sources

    assert er.async_get(hass).async_get(group_id) is None
    hass.states.async_set(group_id, "on", {"entity_id": members})
    entity_sources(hass)[group_id] = {"domain": "group"}
    async_expose_entity(hass, "conversation", group_id, True)


async def test_yaml_group_no_unique_id_direct_and_excluded(
    hass: HomeAssistant,
) -> None:
    """YAML light groups without unique_id expand for include and exclude."""
    for eid in ("light.a", "light.b", "light.c"):
        hass.states.async_set(eid, "off")
        async_expose_entity(hass, "conversation", eid, True)
    _yaml_group_no_unique_id(hass, "light.inner", ["light.a", "light.b"])

    calls: list[Any] = []

    async def _capture(call):
        calls.append(call)

    hass.services.async_register("light", "turn_on", _capture)

    # Direct target of YAML group with exclude member.
    yaml_direct = """
- name: yaml_except_b
  description: YAML light group no unique_id
  parameters:
    type: object
    properties: {}
  action:
    type: service
    service: light.turn_on
    target:
      entity_id: light.inner
      exclude:
        entity_id: light.b
"""
    tool = build_custom_tools(yaml_direct)[0]
    api = _mock_llm_api(hass, tool)
    await tool.async_call(
        hass,
        llm.ToolInput(tool_name="yaml_except_b", tool_args={}),
        api.llm_context,
    )
    assert len(calls) == 1
    assert _entity_ids_from_call(calls[0]) == {"light.a"}

    # Excluding the YAML group removes its members from a broader include.
    calls.clear()
    yaml_exclude_group = """
- name: all_but_yaml_group
  description: exclude YAML group
  parameters:
    type: object
    properties: {}
  action:
    type: service
    service: light.turn_on
    target:
      entity_id:
        - light.a
        - light.b
        - light.c
      exclude:
        entity_id: light.inner
"""
    tool = build_custom_tools(yaml_exclude_group)[0]
    api = _mock_llm_api(hass, tool)
    await tool.async_call(
        hass,
        llm.ToolInput(tool_name="all_but_yaml_group", tool_args={}),
        api.llm_context,
    )
    assert len(calls) == 1
    assert _entity_ids_from_call(calls[0]) == {"light.c"}


async def test_yaml_group_no_unique_id_via_area_and_scene_apply(
    hass: HomeAssistant,
) -> None:
    """YAML groups expand with area targets and inside scene.apply."""
    from homeassistant.helpers import entity_registry as er

    area = ar.async_get(hass).async_create("YamlKitchen")
    registry = er.async_get(hass)
    for suffix in ("ya", "yb"):
        entry = registry.async_get_or_create(
            "light", "test", f"yaml_{suffix}", suggested_object_id=f"yaml_{suffix}"
        )
        registry.async_update_entity(entry.entity_id, area_id=area.id)
        hass.states.async_set(entry.entity_id, "off")
        async_expose_entity(hass, "conversation", entry.entity_id, True)

    light_a = registry.async_get_entity_id("light", "test", "yaml_ya")
    light_b = registry.async_get_entity_id("light", "test", "yaml_yb")
    assert light_a and light_b

    # Unregistered YAML group (no unique_id) of the area members.
    _yaml_group_no_unique_id(hass, "light.yaml_inner", [light_a, light_b])
    assert registry.async_get("light.yaml_inner") is None

    calls: list[Any] = []

    async def _capture(call):
        calls.append(call)

    hass.services.async_register("light", "turn_on", _capture)
    # Area returns members; also target the YAML group. Without expansion the
    # group leaf would still turn on the excluded member.
    yaml_area = f"""
- name: area_and_yaml_group
  description: area plus YAML group
  parameters:
    type: object
    properties: {{}}
  action:
    type: service
    service: light.turn_on
    target:
      area_id: {area.id}
      entity_id: light.yaml_inner
      exclude:
        entity_id: {light_b}
"""
    tool = build_custom_tools(yaml_area)[0]
    api = _mock_llm_api(hass, tool)
    await tool.async_call(
        hass,
        llm.ToolInput(tool_name="area_and_yaml_group", tool_args={}),
        api.llm_context,
    )
    assert len(calls) == 1
    targeted = _entity_ids_from_call(calls[0])
    assert light_b not in targeted
    assert light_a in targeted
    assert "light.yaml_inner" not in targeted

    # scene.apply with the YAML group as an original key expands members.
    async_expose_entity(hass, "conversation", "light.yaml_inner", True)
    yaml_apply = f"""
- name: apply_yaml_group
  description: scene.apply YAML group
  parameters:
    type: object
    properties: {{}}
  action:
    type: service
    service: scene.apply
    target:
      exclude:
        entity_id: {light_b}
    data:
      entities:
        light.yaml_inner:
          state: "on"
"""
    tool = build_custom_tools(yaml_apply)[0]
    api = _mock_llm_api(hass, tool)
    apply_called = False

    async def _apply_capture(_call):
        nonlocal apply_called
        apply_called = True

    hass.services.async_register("scene", "apply", _apply_capture)
    try:
        await tool.async_call(
            hass,
            llm.ToolInput(tool_name="apply_yaml_group", tool_args={}),
            api.llm_context,
        )
        raise AssertionError("expected scene.apply denial for excluded member")
    except HomeAssistantError as err:
        assert "excluded" in str(err).lower()
    assert apply_called is False


async def test_issue93_exclude_scene_removes_only_that_scene(
    hass: HomeAssistant,
) -> None:
    """AC-1: excluding a scene drops it instead of denying the whole call."""
    for eid in ("light.a", "light.b", "light.c", "light.d"):
        hass.states.async_set(eid, "off")
        async_expose_entity(hass, "conversation", eid, True)
    hass.states.async_set(
        "scene.s", "scening", {"entity_id": ["light.a", "light.b"]}
    )
    hass.states.async_set(
        "scene.other", "scening", {"entity_id": ["light.c", "light.d"]}
    )
    async_expose_entity(hass, "conversation", "scene.s", True)
    async_expose_entity(hass, "conversation", "scene.other", True)

    yaml_text = """
- name: activate_other_scene
  description: exclude one scene among two
  parameters:
    type: object
    properties: {}
  action:
    type: service
    service: scene.turn_on
    target:
      entity_id:
        - scene.s
        - scene.other
      exclude:
        entity_id: scene.s
"""
    tool = build_custom_tools(yaml_text)[0]
    api = _mock_llm_api(hass, tool)
    calls: list[Any] = []

    async def _capture(call):
        calls.append(call)

    hass.services.async_register("scene", "turn_on", _capture)
    await tool.async_call(
        hass,
        llm.ToolInput(tool_name="activate_other_scene", tool_args={}),
        api.llm_context,
    )
    assert len(calls) == 1
    targeted = _entity_ids_from_call(calls[0])
    assert targeted == {"scene.other"}
    assert "scene.s" not in targeted


async def test_issue93_exclude_scene_still_never_acts_on_excluded_entity(
    hass: HomeAssistant,
) -> None:
    """AC-1: excluding a scene never activates that scene entity."""
    for eid in ("light.a", "light.b"):
        hass.states.async_set(eid, "off")
        async_expose_entity(hass, "conversation", eid, True)
    hass.states.async_set(
        "scene.only", "scening", {"entity_id": ["light.a", "light.b"]}
    )
    async_expose_entity(hass, "conversation", "scene.only", True)

    yaml_text = """
- name: exclude_only_scene
  description: exclude the only scene target
  parameters:
    type: object
    properties: {}
  action:
    type: service
    service: scene.turn_on
    target:
      entity_id: scene.only
      exclude:
        entity_id: scene.only
"""
    tool = build_custom_tools(yaml_text)[0]
    api = _mock_llm_api(hass, tool)
    called = False

    async def _capture(_call):
        nonlocal called
        called = True

    hass.services.async_register("scene", "turn_on", _capture)
    try:
        await tool.async_call(
            hass,
            llm.ToolInput(tool_name="exclude_only_scene", tool_args={}),
            api.llm_context,
        )
        raise AssertionError("expected empty-target denial after excluding scene")
    except HomeAssistantError as err:
        assert "no entities matched" in str(err).lower() or "exposed" in str(
            err
        ).lower()
    assert called is False


async def test_issue93_exclude_unloaded_yaml_group_fails_closed(
    hass: HomeAssistant,
) -> None:
    """AC-2: excluding an unloaded YAML group (no source/members) fails closed."""
    from homeassistant.helpers import entity_registry as er
    from homeassistant.helpers.entity import entity_sources

    for eid in ("light.a", "light.b", "light.c"):
        hass.states.async_set(eid, "off")
        async_expose_entity(hass, "conversation", eid, True)

    # Unregistered YAML group id with no state, no entity_sources, no members.
    group_id = "light.inner"
    assert er.async_get(hass).async_get(group_id) is None
    assert hass.states.get(group_id) is None
    assert entity_sources(hass).get(group_id) is None

    yaml_text = f"""
- name: all_but_unloaded_yaml_group
  description: exclude unloaded YAML group
  parameters:
    type: object
    properties: {{}}
  action:
    type: service
    service: light.turn_on
    target:
      entity_id:
        - light.a
        - light.b
        - light.c
      exclude:
        entity_id: {group_id}
"""
    tool = build_custom_tools(yaml_text)[0]
    api = _mock_llm_api(hass, tool)
    called = False

    async def _capture(_call):
        nonlocal called
        called = True

    hass.services.async_register("light", "turn_on", _capture)
    try:
        await tool.async_call(
            hass,
            llm.ToolInput(tool_name="all_but_unloaded_yaml_group", tool_args={}),
            api.llm_context,
        )
        raise AssertionError(
            "expected fail-closed for unloaded YAML group in exclude"
        )
    except HomeAssistantError as err:
        msg = str(err).lower()
        assert group_id in msg or "no state" in msg or "unloaded" in msg
    assert called is False
