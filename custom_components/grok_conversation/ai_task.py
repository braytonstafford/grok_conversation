"""AI Task platform for xAI Grok."""

from __future__ import annotations

import base64
import inspect
import logging
from json import JSONDecodeError
from math import isclose
from typing import TYPE_CHECKING, Any

import openai
from homeassistant.components import ai_task, conversation
from homeassistant.core import HomeAssistant
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers import llm, selector
from homeassistant.helpers.chat_session import async_get_chat_session
from homeassistant.helpers.entity_platform import AddConfigEntryEntitiesCallback
from homeassistant.util.json import json_loads

try:
    import probatio
except ImportError:  # pragma: no cover
    probatio = None  # type: ignore[assignment]
import voluptuous as vol

from .const import (
    CONF_IMAGE_MODEL,
    CONF_PROMPT,
    LOGGER,
    RECOMMENDED_IMAGE_GENERATION_MODEL,
)
from .entity import GrokBaseLLMEntity
from .log_privacy import exception_log_meta, format_ha_error, log_exception_at

if TYPE_CHECKING:
    from homeassistant.config_entries import ConfigSubentry

    from . import OpenAIConfigEntry

PARALLEL_UPDATES = 0

_DEFAULT_EVALUATE_SYSTEM_PROMPT = (
    "You are a Home Assistant expert and help users with their tasks."
)

_NUMBER_0_1 = {"number": {"min": 0, "max": 1, "step": 0.01}}


def _number_field(*, maximum: float = 1.0) -> dict[str, Any]:
    """Object-selector field for a probability or score number."""
    return {
        "selector": {
            "number": {"min": 0, "max": maximum, "step": 0.01},
        },
        "required": True,
    }


def _structure_schema(fields: dict[Any, Any]) -> Any:
    """Build a structure schema compatible with the installed HA version."""
    if probatio is not None:
        mapped: dict[Any, Any] = {}
        for key, value in fields.items():
            if isinstance(key, vol.Required):
                mapped[probatio.Required(key.schema)] = value
            elif isinstance(key, vol.Optional):
                mapped[probatio.Optional(key.schema)] = value
            else:
                mapped[key] = value
        return probatio.Schema(mapped)
    return vol.Schema(fields)


_PROBABILITY_ABS_TOL = 1e-6


def _is_probability(value: Any) -> bool:
    """Return whether a value is a finite probability in [0, 1]."""
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and 0 <= float(value) <= 1
    )


def _is_distribution(probabilities: list[float], size: int) -> bool:
    """Return whether probabilities cover all criteria and sum to about 1."""
    return (
        len(probabilities) == size
        and all(_is_probability(value) for value in probabilities)
        and isclose(sum(probabilities), 1.0, abs_tol=_PROBABILITY_ABS_TOL)
    )


def build_evaluation_structure(questions: dict[str, Any]) -> Any:
    """Build a structured-output schema for an evaluation task's answers."""
    fields: dict[Any, Any] = {}
    for question_id, question in questions.items():
        qtype = question["type"]
        if qtype == "noul":
            object_fields = {"noul": _number_field()}
        elif qtype == "choice":
            criteria = question["criteria"]
            # Select/enum so the model can only return a valid criterion key.
            object_fields = {
                "choice": {
                    "selector": {
                        "select": {
                            "options": list(criteria.keys()),
                            "mode": "dropdown",
                        }
                    },
                    "required": True,
                },
                "probabilities": {
                    "selector": {
                        "object": {
                            "fields": {
                                option: _number_field() for option in criteria
                            }
                        }
                    },
                    "required": True,
                },
            }
        elif qtype == "score":
            criteria = question["criteria"]
            max_index = max(len(criteria) - 1, 0)
            object_fields = {
                "score": _number_field(maximum=float(max_index)),
                "probabilities": {
                    "selector": {
                        "object": {
                            "fields": {
                                str(index): _number_field()
                                for index in range(len(criteria))
                            }
                        }
                    },
                    "required": True,
                },
            }
        else:
            raise HomeAssistantError(
                f"Unsupported evaluation question type: {qtype}"
            )
        fields[vol.Required(question_id)] = selector.selector(
            {"object": {"fields": object_fields}}
        )
    return _structure_schema(fields)


def build_evaluation_instructions(task: Any) -> str:
    """Build the user prompt for an evaluation task."""
    lines = [
        f"Task: {task.name}",
        "Evaluate the questions below against the shared state and any "
        "attachments. Respond with JSON matching the schema. Probabilities "
        "for each question must be between 0 and 1 and should sum to about 1.",
        "",
    ]
    state = getattr(task, "state", None)
    if state is not None:
        if isinstance(state, str):
            state_text = state
        else:
            from homeassistant.helpers.json import json_dumps

            state_text = json_dumps(state)
        lines.extend(["State:", state_text, ""])
    else:
        lines.extend(["State: (none — use attachments only)", ""])

    lines.append("Questions:")
    for question_id, question in task.questions.items():
        qtype = question["type"]
        instructions = question["instructions"]
        if qtype == "noul":
            lines.append(f"- {question_id} [noul]: {instructions}")
        elif qtype == "choice":
            criteria = ", ".join(
                f"{key}={desc}" for key, desc in question["criteria"].items()
            )
            lines.append(
                f"- {question_id} [choice]: {instructions} Options: {criteria}"
            )
        elif qtype == "score":
            levels = "; ".join(
                f"{index}={desc}"
                for index, desc in enumerate(question["criteria"])
            )
            lines.append(
                f"- {question_id} [score]: {instructions} Levels: {levels}"
            )
        else:
            lines.append(f"- {question_id} [{qtype}]: {instructions}")
    return "\n".join(lines)


def parse_evaluation_response(
    raw: dict[str, Any], questions: dict[str, Any]
) -> dict[str, Any]:
    """Convert structured JSON into EvaluationAnswer instances.

    Validates answers against the questions (core PR #196806 contract):
    probabilities in [0, 1] summing to ~1, choice among criteria and most
    likely, score within 0..len-1 matching the expected level index.
    """
    noul_cls = getattr(ai_task, "NoulAnswer", None)
    choice_cls = getattr(ai_task, "ChoiceAnswer", None)
    score_cls = getattr(ai_task, "ScoreAnswer", None)
    if noul_cls is None or choice_cls is None or score_cls is None:
        raise HomeAssistantError(
            "This Home Assistant version does not expose AI Task evaluation "
            "answer types"
        )

    answers: dict[str, Any] = {}
    for question_id, question in questions.items():
        if question_id not in raw:
            raise HomeAssistantError(
                f"Grok evaluation response missing question {question_id}"
            )
        item = raw[question_id]
        if not isinstance(item, dict):
            raise HomeAssistantError(
                f"Grok evaluation answer for {question_id} was not an object"
            )
        qtype = question["type"]
        try:
            if qtype == "noul":
                noul = float(item["noul"])
                if not _is_probability(noul):
                    raise HomeAssistantError(
                        f"Grok evaluation noul for {question_id} must be "
                        "a probability between 0 and 1"
                    )
                answers[question_id] = noul_cls(noul=noul)
            elif qtype == "choice":
                criteria = question["criteria"]
                choice = str(item["choice"])
                if choice not in criteria:
                    # Model choice text can reach HA ERROR logs via str(exception).
                    LOGGER.debug(
                        "Grok evaluation choice for %s must be one of %s; got %r",
                        question_id,
                        sorted(criteria),
                        choice,
                    )
                    raise HomeAssistantError(
                        f"Grok evaluation choice for {question_id} must be "
                        f"one of {sorted(criteria)}"
                    )
                probs_raw = item["probabilities"]
                if not isinstance(probs_raw, dict):
                    raise HomeAssistantError(
                        f"Grok evaluation probabilities for {question_id} "
                        "must be an object"
                    )
                probabilities = {
                    str(key): float(value) for key, value in probs_raw.items()
                }
                if set(probabilities) != set(criteria):
                    raise HomeAssistantError(
                        f"Grok evaluation probabilities for {question_id} "
                        "must include exactly one entry per criterion"
                    )
                values = list(probabilities.values())
                if not _is_distribution(values, len(criteria)):
                    raise HomeAssistantError(
                        f"Grok evaluation probabilities for {question_id} "
                        "must be in [0, 1] and sum to about 1"
                    )
                if probabilities[choice] != max(values):
                    raise HomeAssistantError(
                        f"Grok evaluation choice for {question_id} must be "
                        "the most likely option"
                    )
                answers[question_id] = choice_cls(
                    choice=choice,
                    probabilities=probabilities,
                )
            elif qtype == "score":
                levels = question["criteria"]
                raw_score = item["score"]
                if isinstance(raw_score, bool) or not isinstance(
                    raw_score, (int, float)
                ):
                    raise HomeAssistantError(
                        f"Grok evaluation score for {question_id} must be "
                        "a number"
                    )
                score = float(raw_score)
                if not (0 <= score <= len(levels) - 1):
                    raise HomeAssistantError(
                        f"Grok evaluation score for {question_id} must be "
                        f"between 0 and {len(levels) - 1}"
                    )
                probs_raw = item["probabilities"]
                if isinstance(probs_raw, dict):
                    probabilities = [
                        float(probs_raw[str(index)])
                        for index in range(len(levels))
                    ]
                elif isinstance(probs_raw, list):
                    probabilities = [float(value) for value in probs_raw]
                else:
                    raise HomeAssistantError(
                        f"Grok evaluation score probabilities for "
                        f"{question_id} must be an object or list"
                    )
                if not _is_distribution(probabilities, len(levels)):
                    raise HomeAssistantError(
                        f"Grok evaluation score probabilities for "
                        f"{question_id} must be in [0, 1] and sum to about 1"
                    )
                expected = sum(
                    index * value
                    for index, value in enumerate(probabilities)
                )
                if not isclose(score, expected, abs_tol=_PROBABILITY_ABS_TOL):
                    raise HomeAssistantError(
                        f"Grok evaluation score for {question_id} must match "
                        "the expected level from its probabilities"
                    )
                answers[question_id] = score_cls(
                    score=score,
                    probabilities=probabilities,
                )
            else:
                raise HomeAssistantError(
                    f"Unsupported evaluation question type: {qtype}"
                )
        except HomeAssistantError:
            raise
        except (KeyError, TypeError, ValueError) as err:
            # Parsing exceptions can embed model field values; keep those at DEBUG.
            LOGGER.debug(
                "Grok evaluation answer for %s is malformed: %s",
                question_id,
                err,
                exc_info=True,
            )
            raise HomeAssistantError(
                f"Grok evaluation answer for {question_id} is malformed"
            ) from None
    return answers


async def async_setup_entry(
    hass: HomeAssistant,
    config_entry: OpenAIConfigEntry,
    async_add_entities: AddConfigEntryEntitiesCallback,
) -> None:
    """Set up AI Task entities."""
    for subentry in config_entry.subentries.values():
        if subentry.subentry_type != "ai_task_data":
            continue

        async_add_entities(
            [GrokAITaskEntity(config_entry, subentry)],
            config_subentry_id=subentry.subentry_id,
        )


class GrokAITaskEntity(ai_task.AITaskEntity, GrokBaseLLMEntity):
    """Grok AI Task entity (generate_data + generate_image + evaluate)."""

    def __init__(
        self, entry: OpenAIConfigEntry, subentry: ConfigSubentry
    ) -> None:
        """Initialize the entity."""
        super().__init__(entry, subentry)
        features = ai_task.AITaskEntityFeature.GENERATE_DATA

        # HA 2026.7.0 already defines these; getattr keeps older cores safe.
        support_attachments = getattr(
            ai_task.AITaskEntityFeature, "SUPPORT_ATTACHMENTS", None
        )
        generate_image = getattr(
            ai_task.AITaskEntityFeature, "GENERATE_IMAGE", None
        )
        # EVALUATE arrived after 2026.10 — advertise only when HA exposes it.
        evaluate = getattr(ai_task.AITaskEntityFeature, "EVALUATE", None)

        # Attachments: images (vision Chat Completions) + documents (PDF/text
        # via Files API → Responses input_file), and generate_image edit refs.
        # Always advertise when HA defines the feature — document turns do not
        # require a vision-capable chat model.
        if support_attachments is not None:
            features |= support_attachments
        if generate_image is not None:
            features |= generate_image
        if evaluate is not None:
            features |= evaluate

        self._attr_supported_features = features

    async def _async_generate_data(
        self,
        task: ai_task.GenDataTask,
        chat_log: conversation.ChatLog,
    ) -> ai_task.GenDataTaskResult:
        """Handle a generate data task."""
        try:
            await self._async_handle_chat_log(
                chat_log,
                structure=task.structure,
                structure_name=task.name,
                service="ai_task",
                fallback_model="",  # no conversation fallback for AI Task
            )
        except HomeAssistantError:
            raise
        except Exception as err:
            log_exception_at(
                LOGGER,
                logging.ERROR,
                "Error in AI Task generate_data",
                err,
                exc_info=True,
            )
            raise HomeAssistantError(
                format_ha_error("Error talking to xAI", err)
            ) from err

        if not isinstance(chat_log.content[-1], conversation.AssistantContent):
            raise HomeAssistantError(
                "Last content in chat log is not an AssistantContent"
            )

        text = chat_log.content[-1].content or ""

        if not task.structure:
            return ai_task.GenDataTaskResult(
                conversation_id=chat_log.conversation_id,
                data=text,
            )

        try:
            data = json_loads(text)
        except JSONDecodeError as err:
            LOGGER.error(
                "Failed to parse JSON response: %s (response_chars=%s)",
                exception_log_meta(err),
                len(text),
            )
            LOGGER.debug(
                "Failed to parse JSON response: %s. Response: %s",
                err,
                text,
            )
            raise HomeAssistantError(
                "Error with Grok structured response"
            ) from err

        if not isinstance(data, dict):
            LOGGER.error(
                "Structured response was not a dict: %s (response_chars=%s)",
                type(data).__name__,
                len(text),
            )
            LOGGER.debug(
                "Structured response was not a dict: %s. Response: %s",
                type(data).__name__,
                text,
            )
            raise HomeAssistantError("Error with Grok structured response")

        return ai_task.GenDataTaskResult(
            conversation_id=chat_log.conversation_id,
            data=data,
        )

    async def _async_generate_image(
        self,
        task: ai_task.GenImageTask,
        chat_log: conversation.ChatLog,
    ) -> ai_task.GenImageTaskResult:
        """Handle a generate image task (optional reference attachments → edits)."""
        from . import (
            async_generate_or_edit_image,
            async_reference_images_from_attachments,
            format_images_response,
            require_edit_capable_model,
        )

        model = self.subentry.data.get(
            CONF_IMAGE_MODEL, RECOMMENDED_IMAGE_GENERATION_MODEL
        )
        # Always request b64 so GenImageTaskResult can return raw bytes.
        call_data: dict = {
            CONF_PROMPT: task.instructions,
            "n": 1,
            "response_format": "b64_json",
        }

        attachments = getattr(task, "attachments", None) or None
        reference_images = None
        if attachments:
            require_edit_capable_model(model)
            reference_images = await async_reference_images_from_attachments(
                self.hass, list(attachments)
            )

        client = self.entry.runtime_data
        try:
            response = await async_generate_or_edit_image(
                client,
                model=model,
                call_data=call_data,
                reference_images=reference_images,
            )
        except openai.OpenAIError as err:
            LOGGER.debug("AI Task generate_image detail: %s", err, exc_info=True)
            raise HomeAssistantError(
                format_ha_error("Error generating image", err)
            ) from err

        formatted = format_images_response(
            response, model=model, response_format="b64_json"
        )
        b64 = formatted["images"][0].get("b64_json")
        if not b64:
            raise HomeAssistantError("Image generation response missing b64_json")

        mime_type = formatted["images"][0].get("mime_type") or "image/jpeg"
        image_data = base64.b64decode(b64)

        chat_log.async_add_assistant_content_without_tools(
            conversation.AssistantContent(
                agent_id=self.entity_id,
                content=formatted.get("revised_prompt") or task.instructions,
            )
        )

        return ai_task.GenImageTaskResult(
            image_data=image_data,
            conversation_id=chat_log.conversation_id,
            mime_type=mime_type,
            model=model,
            revised_prompt=formatted.get("revised_prompt"),
        )

    async def _async_evaluate(self, task: Any) -> Any:
        """Handle an evaluation task via the structured-output chat path.

        Present on the entity for forward compatibility. HA only calls this when
        ``AITaskEntityFeature.EVALUATE`` exists and is advertised; older cores
        (2026.7 / 2026.10) lack the feature and never invoke it.
        """
        result_cls = getattr(ai_task, "EvaluationTaskResult", None)
        if (
            result_cls is None
            or getattr(ai_task.AITaskEntityFeature, "EVALUATE", None) is None
        ):
            raise HomeAssistantError(
                "This Home Assistant version does not support AI Task evaluate"
            )

        structure = build_evaluation_structure(task.questions)
        instructions = build_evaluation_instructions(task)
        try:
            from homeassistant.components.ai_task.const import (
                DEFAULT_SYSTEM_PROMPT as system_prompt,
            )
        except ImportError:  # pragma: no cover
            system_prompt = _DEFAULT_EVALUATE_SYSTEM_PROMPT

        llm_context_kwargs: dict[str, Any] = {
            "platform": self.platform.domain,
            "context": None,
            "language": None,
            "assistant": "ai_task",
            "device_id": None,
        }
        if "agent_id" in inspect.signature(llm.LLMContext).parameters:
            llm_context_kwargs["agent_id"] = self.entity_id

        try:
            with async_get_chat_session(self.hass) as session:
                with conversation.async_get_chat_log(
                    self.hass, session, None
                ) as chat_log:
                    await chat_log.async_provide_llm_data(
                        llm.LLMContext(**llm_context_kwargs),
                        user_llm_prompt=system_prompt,
                        user_llm_hass_api=None,
                    )
                    chat_log.async_add_user_content(
                        conversation.UserContent(
                            instructions,
                            attachments=getattr(task, "attachments", None),
                        )
                    )
                    await self._async_handle_chat_log(
                        chat_log,
                        structure=structure,
                        structure_name=task.name,
                        service="ai_task",
                        fallback_model="",
                    )
                    if not isinstance(
                        chat_log.content[-1], conversation.AssistantContent
                    ):
                        raise HomeAssistantError(
                            "Last content in chat log is not an AssistantContent"
                        )
                    text = chat_log.content[-1].content or ""
        except HomeAssistantError:
            raise
        except Exception as err:
            log_exception_at(
                LOGGER,
                logging.ERROR,
                "Error in AI Task evaluate",
                err,
                exc_info=True,
            )
            raise HomeAssistantError(
                format_ha_error("Error talking to xAI", err)
            ) from err

        try:
            data = json_loads(text)
        except JSONDecodeError as err:
            LOGGER.error(
                "Failed to parse evaluation JSON: %s (response_chars=%s)",
                exception_log_meta(err),
                len(text),
            )
            LOGGER.debug(
                "Failed to parse evaluation JSON: %s. Response: %s",
                err,
                text,
            )
            raise HomeAssistantError(
                "Error with Grok evaluation structured response"
            ) from err

        if not isinstance(data, dict):
            raise HomeAssistantError(
                "Error with Grok evaluation structured response"
            )

        return result_cls(
            answers=parse_evaluation_response(data, task.questions)
        )
