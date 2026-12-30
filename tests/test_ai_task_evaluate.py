"""Tests for AI Task evaluate (structured evaluation) support."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any, Literal
from unittest.mock import AsyncMock, MagicMock

import pytest
from homeassistant.components import ai_task
from homeassistant.components.ai_task.const import DATA_COMPONENT
from homeassistant.core import HomeAssistant
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers import entity_registry as er

from custom_components.grok_conversation.ai_task import (
    GrokAITaskEntity,
    build_evaluation_instructions,
    build_evaluation_structure,
    parse_evaluation_response,
)
from custom_components.grok_conversation.entity import format_structured_output
from ha_testing import MockConfigEntry

_HAS_EVALUATE = getattr(ai_task.AITaskEntityFeature, "EVALUATE", None) is not None
_HAS_EVALUATION_TYPES = all(
    hasattr(ai_task, name)
    for name in (
        "NoulAnswer",
        "ChoiceAnswer",
        "ScoreAnswer",
        "EvaluationTask",
        "EvaluationTaskResult",
    )
)
# Latest CI leg sets GROK_REQUIRE_EVALUATE_TYPES=1 so a future HA rename/removal
# fails the job instead of silently falling back to local stubs.
_REQUIRE_REAL_EVALUATION_TYPES = os.environ.get("GROK_REQUIRE_EVALUATE_TYPES") == "1"
if _REQUIRE_REAL_EVALUATION_TYPES and not (
    _HAS_EVALUATION_TYPES and _HAS_EVALUATE
):
    raise RuntimeError(
        "GROK_REQUIRE_EVALUATE_TYPES=1 but this Home Assistant build lacks "
        "AI Task EVALUATE / Evaluation* types"
    )


def _ai_task_entity(hass: HomeAssistant, entry: MockConfigEntry) -> GrokAITaskEntity:
    """Return the loaded Grok AI Task entity for the config entry."""
    registry = er.async_get(hass)
    entity_id = next(
        e.entity_id
        for e in registry.entities.values()
        if e.domain == "ai_task" and e.config_entry_id == entry.entry_id
    )
    entity = hass.data[DATA_COMPONENT].get_entity(entity_id)
    assert isinstance(entity, GrokAITaskEntity)
    return entity


def _completion_response(text: str):
    """Build a minimal chat.completions-like response."""
    message = MagicMock()
    message.content = text
    message.tool_calls = None
    choice = MagicMock()
    choice.message = message
    choice.finish_reason = "stop"
    usage = MagicMock()
    usage.prompt_tokens = 10
    usage.completion_tokens = 5
    result = MagicMock()
    result.choices = [choice]
    result.usage = usage
    return result


@dataclass(slots=True)
class _NoulAnswer:
    noul: float
    type: Literal["noul"] = field(default="noul", init=False)


@dataclass(slots=True)
class _ChoiceAnswer:
    choice: str
    probabilities: dict[str, float]
    type: Literal["choice"] = field(default="choice", init=False)


@dataclass(slots=True)
class _ScoreAnswer:
    score: float
    probabilities: list[float]
    type: Literal["score"] = field(default="score", init=False)


@dataclass(slots=True)
class _EvaluationTaskResult:
    answers: dict[str, Any]


@dataclass(slots=True)
class _EvaluationTask:
    name: str
    questions: dict[str, Any]
    state: Any = None
    attachments: list | None = None


def _evaluation_task(**kwargs: Any) -> Any:
    """Build EvaluationTask from real HA types when available."""
    if _REQUIRE_REAL_EVALUATION_TYPES or _HAS_EVALUATION_TYPES:
        return ai_task.EvaluationTask(**kwargs)
    return _EvaluationTask(**kwargs)


@pytest.fixture
def stub_evaluation_types(monkeypatch: pytest.MonkeyPatch):
    """Install Evaluation* types when the installed HA build lacks them.

    On HA 2026.11+ (latest CI leg) the real types are already present — leave
    them alone so evaluate tests exercise core, not stubs. The latest leg also
    sets GROK_REQUIRE_EVALUATE_TYPES=1 so missing types fail at import.
    """
    if _REQUIRE_REAL_EVALUATION_TYPES or (
        _HAS_EVALUATION_TYPES and _HAS_EVALUATE
    ):
        return

    monkeypatch.setattr(ai_task, "NoulAnswer", _NoulAnswer, raising=False)
    monkeypatch.setattr(ai_task, "ChoiceAnswer", _ChoiceAnswer, raising=False)
    monkeypatch.setattr(ai_task, "ScoreAnswer", _ScoreAnswer, raising=False)
    monkeypatch.setattr(
        ai_task, "EvaluationTaskResult", _EvaluationTaskResult, raising=False
    )
    monkeypatch.setattr(ai_task, "EvaluationTask", _EvaluationTask, raising=False)
    # Advertise EVALUATE so the entity method proceeds past the version guard.
    if not hasattr(ai_task.AITaskEntityFeature, "EVALUATE"):
        monkeypatch.setattr(
            ai_task.AITaskEntityFeature,
            "EVALUATE",
            8,
            raising=False,
        )


def test_build_evaluation_structure_converts_to_json_schema() -> None:
    """Evaluation questions become a strict nested JSON schema."""
    questions = {
        "delivered": {"type": "noul", "instructions": "Arrived?"},
        "location": {
            "type": "choice",
            "instructions": "Where?",
            "criteria": {"door": "Front door", "other": "Elsewhere"},
        },
        "attention": {
            "type": "score",
            "instructions": "Urgency?",
            "criteria": ["None", "Soon", "Now"],
        },
    }
    structure = build_evaluation_structure(questions)
    schema = format_structured_output(structure, None)
    assert schema["type"] == "object"
    assert set(schema["required"]) == {"delivered", "location", "attention"}
    assert schema["properties"]["delivered"]["properties"]["noul"]["type"] == "number"
    assert set(
        schema["properties"]["location"]["properties"]["probabilities"]["properties"]
    ) == {"door", "other"}
    assert set(schema["properties"]["location"]["properties"]["choice"]["enum"]) == {
        "door",
        "other",
    }
    assert set(
        schema["properties"]["attention"]["properties"]["probabilities"]["properties"]
    ) == {"0", "1", "2"}


def test_build_evaluation_instructions_includes_state_and_questions() -> None:
    """Instructions embed state text and each question."""
    task = _evaluation_task(
        name="Delivery check",
        state="Package left at the door.",
        questions={
            "delivered": {"type": "noul", "instructions": "Has it arrived?"},
            "location": {
                "type": "choice",
                "instructions": "Where was it left?",
                "criteria": {"door": "Front door", "other": "Elsewhere"},
            },
        },
    )
    text = build_evaluation_instructions(task)
    assert "Delivery check" in text
    assert "Package left at the door." in text
    assert "delivered [noul]" in text
    assert "location [choice]" in text
    assert "door=Front door" in text


def test_parse_evaluation_response_builds_typed_answers(
    stub_evaluation_types: None,
) -> None:
    """Structured JSON maps onto Noul/Choice/Score answer objects."""
    questions = {
        "delivered": {"type": "noul", "instructions": "Arrived?"},
        "location": {
            "type": "choice",
            "instructions": "Where?",
            "criteria": {"door": "Front door", "other": "Elsewhere"},
        },
        "attention": {
            "type": "score",
            "instructions": "Urgency?",
            "criteria": ["None", "Soon", "Now"],
        },
    }
    answers = parse_evaluation_response(
        {
            "delivered": {"noul": 0.91},
            "location": {
                "choice": "door",
                "probabilities": {"door": 0.8, "other": 0.2},
            },
            "attention": {
                # Expected level = 0*0.1 + 1*0.7 + 2*0.2 = 1.1
                "score": 1.1,
                "probabilities": {"0": 0.1, "1": 0.7, "2": 0.2},
            },
        },
        questions,
    )
    assert answers["delivered"].noul == pytest.approx(0.91)
    assert answers["location"].choice == "door"
    assert answers["location"].probabilities == {"door": 0.8, "other": 0.2}
    assert answers["attention"].score == pytest.approx(1.1)
    assert answers["attention"].probabilities == [0.1, 0.7, 0.2]
    if _REQUIRE_REAL_EVALUATION_TYPES or _HAS_EVALUATION_TYPES:
        assert isinstance(answers["delivered"], ai_task.NoulAnswer)
        assert isinstance(answers["location"], ai_task.ChoiceAnswer)
        assert isinstance(answers["attention"], ai_task.ScoreAnswer)


@pytest.mark.parametrize(
    ("raw", "match"),
    [
        (
            {
                "delivered": {"noul": 7},
                "location": {
                    "choice": "door",
                    "probabilities": {"door": 0.8, "other": 0.2},
                },
            },
            "noul",
        ),
        (
            {
                "delivered": {"noul": 0.9},
                "location": {
                    "choice": "not-an-option",
                    "probabilities": {"door": 0.8, "other": 0.2},
                },
            },
            "not among the criteria",
        ),
        (
            {
                "delivered": {"noul": 0.9},
                "location": {
                    "choice": "door",
                    "probabilities": {"door": 0.8},
                },
            },
            "exactly one entry",
        ),
        (
            {
                "delivered": {"noul": 0.9},
                "location": {
                    "choice": "other",
                    "probabilities": {"door": 0.8, "other": 0.2},
                },
            },
            "most likely",
        ),
        (
            {
                "delivered": {"noul": 0.9},
                "location": {
                    "choice": "door",
                    "probabilities": {"door": 0.5, "other": 0.2},
                },
            },
            "sum to about 1",
        ),
    ],
)
def test_parse_evaluation_response_rejects_invalid_answers(
    stub_evaluation_types: None,
    raw: dict,
    match: str,
) -> None:
    """Invalid noul/choice answers raise HomeAssistantError."""
    questions = {
        "delivered": {"type": "noul", "instructions": "Arrived?"},
        "location": {
            "type": "choice",
            "instructions": "Where?",
            "criteria": {"door": "Front door", "other": "Elsewhere"},
        },
    }
    with pytest.raises(HomeAssistantError, match=match):
        parse_evaluation_response(raw, questions)


def test_parse_evaluation_response_wraps_malformed_fields(
    stub_evaluation_types: None,
) -> None:
    """Missing/non-numeric fields become HomeAssistantError naming the question."""
    questions = {
        "delivered": {"type": "noul", "instructions": "Arrived?"},
    }
    with pytest.raises(HomeAssistantError, match="delivered.*malformed"):
        parse_evaluation_response({"delivered": {}}, questions)
    with pytest.raises(HomeAssistantError, match="delivered.*malformed"):
        parse_evaluation_response({"delivered": {"noul": "nope"}}, questions)


def test_parse_evaluation_choice_error_omits_model_choice(
    stub_evaluation_types: None,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Invalid choice HA error keeps question id, omits model value (#91 R2 SF2)."""
    import logging

    sentinel = "SENTINEL_MODEL_OUTPUT_do_not_log_at_warning"
    questions = {
        "location": {
            "type": "choice",
            "instructions": "Where?",
            "criteria": {"door": "Front door", "other": "Elsewhere"},
        },
    }
    raw = {
        "location": {
            "choice": sentinel,
            "probabilities": {"door": 0.8, "other": 0.2},
        }
    }

    with caplog.at_level(logging.DEBUG):
        with pytest.raises(HomeAssistantError) as excinfo:
            parse_evaluation_response(raw, questions)

    assert "location" in str(excinfo.value)
    assert "not among the criteria" in str(excinfo.value)
    assert sentinel not in str(excinfo.value)
    debug = "\n".join(
        r.getMessage()
        for r in caplog.records
        if r.levelno == logging.DEBUG
        and r.name.startswith("custom_components.grok_conversation")
    )
    assert sentinel in debug


def test_parse_evaluation_malformed_error_omits_parse_detail(
    stub_evaluation_types: None,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Malformed field HA error omits parse exception text (#91 R2 SF2)."""
    import logging

    sentinel = "SENTINEL_MODEL_OUTPUT_do_not_log_at_warning"
    questions = {
        "delivered": {"type": "noul", "instructions": "Arrived?"},
    }

    with caplog.at_level(logging.DEBUG):
        with pytest.raises(HomeAssistantError) as excinfo:
            parse_evaluation_response(
                {"delivered": {"noul": f"bad-{sentinel}"}},
                questions,
            )

    msg = str(excinfo.value)
    assert "delivered" in msg
    assert "malformed" in msg
    assert sentinel not in msg
    assert excinfo.value.__cause__ is None
    debug = "\n".join(
        r.getMessage()
        for r in caplog.records
        if r.levelno == logging.DEBUG
        and r.name.startswith("custom_components.grok_conversation")
    )
    assert sentinel in debug or "could not convert" in debug


@pytest.mark.skipif(
    _HAS_EVALUATE,
    reason="EVALUATE is present on this HA build",
)
async def test_entity_loads_without_evaluate_feature(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
) -> None:
    """Entity loads on HA builds that lack EVALUATE (2026.7 / 2026.10)."""
    assert getattr(ai_task.AITaskEntityFeature, "EVALUATE", None) is None

    entity = _ai_task_entity(hass, mock_config_entry)
    assert hass.states.get(entity.entity_id) is not None
    features = int(entity.supported_features)
    # GENERATE_DATA is always present; EVALUATE must not be advertised.
    assert features & int(ai_task.AITaskEntityFeature.GENERATE_DATA)
    assert features & 8 == 0  # EVALUATE bit from newer HA


@pytest.mark.skipif(
    not _HAS_EVALUATE,
    reason="EVALUATE not present on this HA build",
)
async def test_entity_advertises_evaluate_feature(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
) -> None:
    """Entity advertises EVALUATE when Home Assistant exposes the flag."""
    entity = _ai_task_entity(hass, mock_config_entry)
    features = int(entity.supported_features)
    assert features & int(ai_task.AITaskEntityFeature.GENERATE_DATA)
    assert features & int(ai_task.AITaskEntityFeature.EVALUATE)


async def test_async_evaluate_uses_structured_output_path(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_openai_client: MagicMock,
    stub_evaluation_types: None,
) -> None:
    """_async_evaluate reuses json_schema structured output and returns answers."""
    mock_openai_client.chat.completions.create = AsyncMock(
        return_value=_completion_response(
            '{"delivered":{"noul":0.88},'
            '"location":{"choice":"door","probabilities":{"door":0.75,"other":0.25}}}'
        )
    )

    entity = _ai_task_entity(hass, mock_config_entry)
    evaluate = getattr(ai_task.AITaskEntityFeature, "EVALUATE")
    # On older HA the stub fixture added EVALUATE; ensure the entity advertises it.
    entity._attr_supported_features = (
        ai_task.AITaskEntityFeature.GENERATE_DATA | evaluate
    )

    task = _evaluation_task(
        name="Delivery check",
        state="Left at the front door.",
        questions={
            "delivered": {"type": "noul", "instructions": "Has it arrived?"},
            "location": {
                "type": "choice",
                "instructions": "Where?",
                "criteria": {"door": "Front door", "other": "Elsewhere"},
            },
        },
    )
    result = await entity._async_evaluate(task)

    assert result.answers["delivered"].noul == pytest.approx(0.88)
    assert result.answers["location"].choice == "door"
    if _REQUIRE_REAL_EVALUATION_TYPES or _HAS_EVALUATION_TYPES:
        assert isinstance(result, ai_task.EvaluationTaskResult)
        assert isinstance(result.answers["delivered"], ai_task.NoulAnswer)
    call_kwargs = mock_openai_client.chat.completions.create.call_args.kwargs
    assert call_kwargs["response_format"]["type"] == "json_schema"
    assert call_kwargs["response_format"]["json_schema"]["strict"] is True
    schema = call_kwargs["response_format"]["json_schema"]["schema"]
    assert "delivered" in schema["properties"]
    assert "location" in schema["properties"]


@pytest.mark.skipif(
    _HAS_EVALUATE,
    reason="EVALUATE is present on this HA build",
)
async def test_async_evaluate_raises_when_feature_absent(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
) -> None:
    """Calling evaluate on a core without EVALUATE raises a clear error."""
    assert getattr(ai_task.AITaskEntityFeature, "EVALUATE", None) is None
    entity = _ai_task_entity(hass, mock_config_entry)
    with pytest.raises(HomeAssistantError, match="does not support AI Task evaluate"):
        await entity._async_evaluate(
            SimpleNamespace(
                name="x",
                questions={"q": {"type": "noul", "instructions": "y"}},
                state="z",
                attachments=None,
            )
        )
