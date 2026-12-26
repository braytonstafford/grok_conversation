"""Tests for opt-in custom YAML tools."""

from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

from homeassistant.components import conversation
from homeassistant.components.conversation.chat_log import ChatLog
from homeassistant.components.homeassistant.exposed_entities import async_expose_entity
from homeassistant.core import Context, HomeAssistant
from homeassistant.data_entry_flow import FlowResultType
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers import llm
from pytest_homeassistant_custom_component.common import MockConfigEntry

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
    RECOMMENDED_CHAT_MODEL,
)
from custom_components.grok_conversation.custom_tools import (
    CustomToolsValidationError,
    attach_custom_tools_to_chat_log,
    build_custom_tools,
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
- name: indoor_temp
  description: Read the living room temperature
  parameters:
    type: object
    properties: {}
  action:
    type: template
    value_template: "{{ states('sensor.living_room_temperature') }}"
"""

TWO_TOOLS_YAML = """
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
- name: indoor_temp
  description: Read the living room temperature
  parameters:
    type: object
    properties: {}
  action:
    type: template
    value_template: "{{ states('sensor.living_room_temperature') }}"
"""


def test_parse_custom_tools_yaml_valid() -> None:
    """Valid service + template tools parse cleanly."""
    tools = parse_custom_tools_yaml(TWO_TOOLS_YAML)
    assert [t.name for t in tools] == ["set_porch_brightness", "indoor_temp"]
    assert tools[0].action["type"] == "service"
    assert tools[1].action["type"] == "template"
    assert validate_custom_tools_option("") is None
    assert validate_custom_tools_option(TWO_TOOLS_YAML) is None


def test_parse_rejects_bad_yaml_and_blocked_services() -> None:
    """YAML syntax errors and blocked services raise clear validation errors."""
    assert validate_custom_tools_option("not: [unterminated") == "custom_tools_yaml"
    assert (
        validate_custom_tools_option(
            """
- name: hack
  description: bad
  parameters: {type: object, properties: {}}
  action:
    type: service
    service: shell_command.run
"""
        )
        == "custom_tools_blocked_service"
    )
    try:
        parse_custom_tools_yaml(
            """
- name: 1bad
  description: x
  parameters: {type: object, properties: {}}
  action:
    type: template
    value_template: "hi"
"""
        )
        raise AssertionError("expected validation error")
    except CustomToolsValidationError as err:
        assert "name" in err.message.lower()


def test_format_tool_uses_json_schema() -> None:
    """Custom tools keep their JSON Schema parameters for the model."""
    tools = build_custom_tools(SERVICE_YAML)
    assert len(tools) == 1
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
    assert responses_memory_fingerprint("p", tools_a, model="m") != (
        responses_memory_fingerprint("p", tools_b, model="m")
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


async def test_custom_template_tool_error_returns_to_model(
    hass: HomeAssistant,
) -> None:
    """Broken Jinja becomes a HomeAssistantError for ChatLog to surface."""
    yaml_text = """
- name: bad_template
  description: Intentionally broken
  parameters:
    type: object
    properties: {}
  action:
    type: template
    value_template: "{{ boom_undefined_filter | nope }}"
"""
    tool = build_custom_tools(yaml_text)[0]
    ctx = llm.LLMContext(
        platform=DOMAIN,
        context=Context(),
        language="en",
        assistant="conversation",
        device_id=None,
    )
    try:
        await tool.async_call(
            hass,
            llm.ToolInput(tool_name="bad_template", tool_args={}),
            ctx,
        )
        raise AssertionError("expected template error")
    except HomeAssistantError as err:
        assert "template" in str(err).lower() or "error" in str(err).lower()


async def test_attach_custom_tools_creates_api_when_missing(
    hass: HomeAssistant,
) -> None:
    """Custom tools alone install an llm_api on the chat log."""
    chat_log = ChatLog(hass=hass, conversation_id="conv-attach")
    assert chat_log.llm_api is None
    tools = build_custom_tools(TEMPLATE_YAML)
    attach_custom_tools_to_chat_log(chat_log, tools, hass=hass)
    assert chat_log.llm_api is not None
    assert [t.name for t in chat_log.llm_api.tools] == ["indoor_temp"]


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
        "You are helpful.", [formatted], model="grok-4.3-latest"
    )
    other = dict(formatted)
    other["parameters"] = {
        "type": "object",
        "properties": {"brightness": {"type": "string"}},
    }
    fp2 = responses_memory_fingerprint(
        "You are helpful.", [other], model="grok-4.3-latest"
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
