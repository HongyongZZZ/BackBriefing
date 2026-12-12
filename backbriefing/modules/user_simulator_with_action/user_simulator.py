from __future__ import annotations

import copy
import logging
import os
from typing import Any

import litellm

from backbriefing import api_stats
from backbriefing.prompts import (
    TERMINATION_SIGNAL,
    FULL_RESPONSE_ASSESSMENT_PROMPT,
    INITIAL_USER_REQUEST_PROMPT,
    TASK_BRIEF_ASSESSMENT_PROMPT,
)
from backbriefing.utils.extract_json_reliable import extract_json
from backbriefing.utils.template import parse_messages, strip_system_prompt


logger = logging.getLogger(__name__)
USER_INSPECTION_SIGNAL = os.getenv("USER_INSPECTION_SIGNAL", "[[INSPECTION]]")


class UserSimulatorWithAction:
    """Two-stage user simulator for task-brief-mediated interaction."""

    def __init__(
        self,
        task_desc: str = "",
        single_turn_prompt: str = "",
        interaction_layer: str = "task_brief",
        num_retries: int = 10,
        **llm_kwargs: Any,
    ) -> None:
        if interaction_layer == "brief":
            interaction_layer = "task_brief"
        if interaction_layer != "task_brief":
            raise ValueError(
                "UserSimulatorWithAction requires interaction_layer='task_brief'."
            )

        self.task_desc = task_desc
        self.single_turn_prompt = single_turn_prompt
        self.num_retries = num_retries
        self.llm_kwargs = {
            "temperature": 1.0,
            "max_tokens": 1024,
            **llm_kwargs,
        }
        self.last_trace: dict[str, Any] | None = None

        if "model" not in self.llm_kwargs:
            raise ValueError("Model name must be provided in llm_kwargs.")

    def __call__(self, messages: list[dict[str, Any]]) -> str:
        context = self._build_context(messages)

        if not context["has_assistant_message"]:
            response = self._generate_initial_user_message(context)
            self.last_trace = {
                "stage": "initial",
                "used_full_response": False,
                "response": response,
            }
            return response

        if context["format_error"]:
            full_assessment = self._assess_full_response(context)
            self.last_trace = {
                "stage": "full_response",
                "used_full_response": True,
                "brief_assessment": None,
                "final_assessment": full_assessment,
            }
            return str(full_assessment["response"]).strip()

        brief_assessment = self._assess_brief(context)
        brief_response = str(brief_assessment["response"])

        if USER_INSPECTION_SIGNAL in brief_response:
            final_assessment = self._assess_full_response(context)
            used_full_response = True
        else:
            final_assessment = brief_assessment
            used_full_response = False

        self.last_trace = {
            "stage": "full_response" if used_full_response else "task_brief",
            "used_full_response": used_full_response,
            "brief_assessment": brief_assessment,
            "final_assessment": final_assessment,
        }
        return str(final_assessment["response"]).strip()

    def _build_context(
        self,
        messages: list[dict[str, Any]] | None,
    ) -> dict[str, Any]:
        clean_messages = strip_system_prompt(messages or [])
        last_assistant = self._last_assistant_message(clean_messages)
        task_brief = ""
        full_response = ""
        original_text = ""

        if last_assistant:
            task_brief = str(last_assistant.get("content", ""))
            full_response = str(last_assistant.get("full_response", ""))
            original_text = str(last_assistant.get("original_text", ""))

        last_assistant_idx = self._last_assistant_index(clean_messages)
        prior_messages = (
            clean_messages[:last_assistant_idx]
            if last_assistant_idx is not None
            else clean_messages
        )
        full_response_messages = copy.deepcopy(clean_messages)
        if last_assistant_idx is not None and original_text:
            full_response_messages[last_assistant_idx]["content"] = original_text

        return {
            "task_desc": self.task_desc,
            "single_turn_prompt": self.single_turn_prompt,
            "chat_history": parse_messages(prior_messages, strip_sys_prompt=False),
            "chat_history_with_full_response": parse_messages(
                full_response_messages,
                strip_sys_prompt=False,
            ),
            "has_assistant_message": last_assistant is not None,
            "format_error": bool(
                last_assistant and last_assistant.get("format_error", False)
            ),
            "task_brief": task_brief,
            "full_response": full_response,
        }

    def _generate_initial_user_message(self, context: dict[str, Any]) -> str:
        prompt = INITIAL_USER_REQUEST_PROMPT.format(
            task_desc=context["task_desc"],
            single_turn_prompt=context["single_turn_prompt"],
            chat_history=context["chat_history"],
        )
        return self._call_text_prompt(prompt)

    def _assess_brief(self, context: dict[str, Any]) -> dict[str, Any]:
        prompt = TASK_BRIEF_ASSESSMENT_PROMPT.format(
            task_desc=context["task_desc"],
            single_turn_prompt=context["single_turn_prompt"],
            chat_history=context["chat_history"],
            terminal_signal=TERMINATION_SIGNAL,
            inspection_signal=USER_INSPECTION_SIGNAL,
            current_brief=context["task_brief"],
        )
        return self._call_json_prompt(prompt)

    def _assess_full_response(self, context: dict[str, Any]) -> dict[str, Any]:
        prompt = FULL_RESPONSE_ASSESSMENT_PROMPT.format(
            task_desc=context["task_desc"],
            single_turn_prompt=context["single_turn_prompt"],
            chat_history=context["chat_history_with_full_response"],
            terminal_signal=TERMINATION_SIGNAL,
        )
        return self._call_json_prompt(prompt)

    def _call_json_prompt(self, prompt: str) -> dict[str, Any]:
        required_keys = {"current_answer", "thought", "response"}
        for retry_idx in range(self.num_retries):
            try:
                raw_response = litellm.completion(
                    **self.llm_kwargs,
                    messages=[{"role": "user", "content": prompt}],
                    num_retries=1,
                ).choices[0].message.content
                api_stats.inc_user()
                payload = extract_json(raw_response)
            except Exception as exc:
                logger.error(
                    "[UserSimulatorWithAction] call or parse failed at retry %s: %s",
                    retry_idx + 1,
                    exc,
                )
                continue

            if isinstance(payload, list) and len(payload) == 1:
                payload = payload[0]
            if isinstance(payload, dict) and required_keys <= payload.keys():
                return payload

        raise RuntimeError(
            f"User assessment failed after {self.num_retries} retries."
        )

    def _call_text_prompt(self, prompt: str) -> str:
        for retry_idx in range(self.num_retries):
            try:
                raw_response = litellm.completion(
                    **self.llm_kwargs,
                    messages=[{"role": "user", "content": prompt}],
                    num_retries=1,
                ).choices[0].message.content
                api_stats.inc_user()
            except Exception as exc:
                logger.error(
                    "[UserSimulatorWithAction] initial call failed at retry %s: %s",
                    retry_idx + 1,
                    exc,
                )
                continue

            response = str(raw_response or "").strip()
            if response:
                return response

        raise RuntimeError(
            f"Initial user generation failed after {self.num_retries} retries."
        )

    @staticmethod
    def _last_assistant_message(
        messages: list[dict[str, Any]],
    ) -> dict[str, Any] | None:
        for message in reversed(messages):
            if message.get("role") == "assistant":
                return message
        return None

    @staticmethod
    def _last_assistant_index(
        messages: list[dict[str, Any]],
    ) -> int | None:
        for idx in range(len(messages) - 1, -1, -1):
            if messages[idx].get("role") == "assistant":
                return idx
        return None


UserSimulator = UserSimulatorWithAction
