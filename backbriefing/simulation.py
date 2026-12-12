from __future__ import annotations

import copy
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

from tqdm import tqdm

from backbriefing import ENABLE_BACKBRIEFING_LOGGING
from backbriefing.modules import LLMCollaborator, UserSimulator, UserSimulatorWithAction
from backbriefing.modules.llm_collaborator import normalize_assistant_mode
from backbriefing.prompts import (
    PROACTIVE_SYSTEM_PROMPT,
    TERMINATION_SIGNAL,
    get_task_brief_system_prompt,
)
from backbriefing.utils.extract_markdown import extract_markdown_sections
from backbriefing.utils.format import normalize_interaction_layer


logger = logging.getLogger(__name__)


class ChatSessionSimulator:
    """Run base, proactive, or brief chat simulations."""

    def run_chat_simulation(
        self,
        *,
        task_desc: str,
        single_turn_prompt: str,
        chat_history: list[dict[str, Any]] | None,
        assistant_generation_kwargs: dict[str, Any],
        user_generation_kwargs: dict[str, Any],
        num_samples: int = 1,
        max_new_turns: int = 0,
        add_system_prompt_ratio: float = 0.0,
        assistant_mode: str = "base",
        interaction_layer: str = "none",
        prompt_profile: str | None = None,
        max_workers: int = 8,
        verbose: bool = True,
    ) -> list[list[dict[str, Any]]]:
        self._validate_inputs(
            task_desc,
            single_turn_prompt,
            max_new_turns,
            num_samples,
            assistant_generation_kwargs,
            user_generation_kwargs,
        )

        assistant_mode = normalize_assistant_mode(assistant_mode)
        interaction_layer = normalize_interaction_layer(interaction_layer)
        expected_layer = "task_brief" if assistant_mode == "brief" else "none"
        if interaction_layer != expected_layer:
            raise ValueError(
                f"assistant_mode={assistant_mode!r} requires "
                f"interaction_layer={expected_layer!r}."
            )
        has_task_brief = assistant_mode == "brief"
        if has_task_brief:
            system_prompt = get_task_brief_system_prompt(prompt_profile, task_desc)
        elif assistant_mode == "proactive":
            system_prompt = PROACTIVE_SYSTEM_PROMPT
        else:
            system_prompt = None

        sessions = [
            copy.deepcopy(chat_history or [])
            for _ in range(num_samples)
        ]
        assistant_sessions = [
            self._assistant_history(chat_history or [], has_task_brief)
            for _ in range(num_samples)
        ]

        if system_prompt is not None:
            prompt_count = int(num_samples * add_system_prompt_ratio)
            for session in sessions[:prompt_count]:
                session.insert(0, {"role": "system", "content": system_prompt})
            for session in assistant_sessions[:prompt_count]:
                session.insert(0, {"role": "system", "content": system_prompt})

        user_simulator_cls = (
            UserSimulatorWithAction if has_task_brief else UserSimulator
        )
        user_simulators = [
            user_simulator_cls(
                task_desc=task_desc,
                single_turn_prompt=single_turn_prompt,
                **(
                    {"interaction_layer": "task_brief"}
                    if has_task_brief
                    else {}
                ),
                **user_generation_kwargs,
            )
            for _ in range(num_samples)
        ]

        current_roles = [
            self._determine_starting_role(session)
            for session in sessions
        ]
        message_budgets = [max_new_turns] * num_samples
        active = {
            idx for idx, budget in enumerate(message_budgets)
            if budget > 0
        }

        progress = tqdm(
            total=max_new_turns,
            desc="Simulating chat",
            disable=not (ENABLE_BACKBRIEFING_LOGGING and verbose),
        )

        while active:
            user_indices = [
                idx for idx in active
                if current_roles[idx] == "user"
            ]
            if user_indices:
                with ThreadPoolExecutor(max_workers=max_workers) as pool:
                    futures = {
                        pool.submit(
                            user_simulators[idx],
                            sessions[idx],
                        ): idx
                        for idx in user_indices
                    }
                    for future in as_completed(futures):
                        idx = futures[future]
                        response = future.result()
                        trace = getattr(
                            user_simulators[idx],
                            "last_trace",
                            None,
                        )
                        sessions[idx].append(
                            {"role": "user", "content": response}
                        )
                        assistant_sessions[idx].append(
                            {"role": "user", "content": response}
                        )

                        if has_task_brief and trace:
                            self._apply_user_visibility(
                                sessions[idx][:-1],
                                bool(trace.get("used_full_response", False)),
                            )

                        self._advance(
                            idx,
                            response,
                            "assistant",
                            current_roles,
                            message_budgets,
                            active,
                        )
                progress.update(1)

            if not active:
                break

            assistant_indices = [
                idx for idx in active
                if current_roles[idx] == "assistant"
            ]
            if not assistant_indices:
                continue

            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                futures = {
                    pool.submit(
                        LLMCollaborator(
                            method=assistant_mode,
                            prompt_profile=prompt_profile,
                            task_desc=task_desc,
                            **assistant_generation_kwargs,
                        ),
                        assistant_sessions[idx],
                    ): idx
                    for idx in assistant_indices
                }
                responses = {
                    futures[future]: future.result()
                    for future in futures
                }

            for idx, response in responses.items():
                if has_task_brief:
                    parsed = extract_markdown_sections(response)
                    assistant_message = {
                        "role": "assistant",
                        "content": parsed["interaction_content"],
                        "full_response": parsed["full_response"],
                        "original_text": parsed["original_text"],
                    }
                    if not parsed["format_valid"]:
                        assistant_message["format_error"] = True
                        assistant_message["used_full_response"] = True
                    sessions[idx].append(assistant_message)
                    assistant_sessions[idx].append(
                        {
                            "role": "assistant",
                            "content": parsed["original_text"],
                        }
                    )
                else:
                    response = response.strip()
                    sessions[idx].append(
                        {"role": "assistant", "content": response}
                    )
                    assistant_sessions[idx].append(
                        {"role": "assistant", "content": response}
                    )

                self._advance(
                    idx,
                    response,
                    "user",
                    current_roles,
                    message_budgets,
                    active,
                )
            progress.update(1)

        progress.close()
        return sessions

    @staticmethod
    def _assistant_history(
        chat_history: list[dict[str, Any]],
        has_task_brief: bool,
    ) -> list[dict[str, Any]]:
        history = []
        for source_message in copy.deepcopy(chat_history):
            if source_message.get("role") == "assistant" and has_task_brief:
                source_message = {
                    "role": "assistant",
                    "content": (
                        source_message.get("original_text")
                        or source_message.get("full_response")
                        or source_message.get("content", "")
                    ),
                }
            history.append(source_message)
        return history

    @classmethod
    def _apply_user_visibility(
        cls,
        messages: list[dict[str, Any]],
        used_full_response: bool,
    ) -> None:
        assistant_idx = cls._last_assistant_index(messages)
        if assistant_idx is None:
            return

        assistant_message = messages[assistant_idx]
        used_full_response = bool(
            assistant_message.get("format_error")
            or used_full_response
        )
        assistant_message["used_full_response"] = used_full_response
        if used_full_response:
            assistant_message["content"] = (
                assistant_message.get("original_text")
                or assistant_message.get("content", "")
            )

    def _advance(
        self,
        idx: int,
        response: str,
        next_role: str,
        current_roles: list[str],
        message_budgets: list[int],
        active: set[int],
    ) -> None:
        message_budgets[idx] -= 1
        if (
            message_budgets[idx] == 0
            or self._should_terminate_conversation(response)
        ):
            current_roles[idx] = "terminated"
            active.discard(idx)
        else:
            current_roles[idx] = next_role

    @staticmethod
    def _validate_inputs(
        task_desc: str,
        single_turn_prompt: str,
        max_new_turns: int,
        num_samples: int,
        assistant_generation_kwargs: dict[str, Any],
        user_generation_kwargs: dict[str, Any],
    ) -> None:
        if not isinstance(task_desc, str) or not task_desc.strip():
            raise ValueError("`task_desc` must be a non-empty string.")
        if not isinstance(single_turn_prompt, str) or not single_turn_prompt.strip():
            raise ValueError("`single_turn_prompt` must be a non-empty string.")
        if not isinstance(max_new_turns, int) or max_new_turns < 0:
            raise ValueError("`max_new_turns` must be a non-negative integer.")
        if not isinstance(num_samples, int) or num_samples < 1:
            raise ValueError("`num_samples` must be a positive integer.")
        if not assistant_generation_kwargs.get("model"):
            raise ValueError(
                "`assistant_generation_kwargs` must include a model."
            )
        if not user_generation_kwargs.get("model"):
            raise ValueError(
                "`user_generation_kwargs` must include a model."
            )

    @staticmethod
    def _determine_starting_role(
        chat_history: list[dict[str, Any]],
    ) -> str:
        if chat_history and chat_history[-1].get("role") == "user":
            return "assistant"
        return "user"

    @staticmethod
    def _last_assistant_index(
        chat_history: list[dict[str, Any]],
    ) -> int | None:
        for idx in range(len(chat_history) - 1, -1, -1):
            if chat_history[idx].get("role") == "assistant":
                return idx
        return None

    @staticmethod
    def _should_terminate_conversation(response: str) -> bool:
        return TERMINATION_SIGNAL in str(response)
