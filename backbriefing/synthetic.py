from __future__ import annotations

import copy
import logging
from typing import Any

import numpy as np

from backbriefing.reward import multiturn_aware_reward
from backbriefing.simulation import ChatSessionSimulator
from backbriefing.utils.format import (
    is_interaction_layer_format,
    normalize_interaction_layer,
)
from backbriefing.utils.read_tokens import assistant_read_token_amount
from backbriefing.utils.template import strip_system_prompt


logger = logging.getLogger(__name__)


def _format_error_rewards(
    *,
    chat_history: list[dict[str, Any]],
    candidate: dict[str, Any],
    metric_names: list[str],
    metric_weights: list[float],
    num_samples: int,
) -> tuple[dict[str, list[float]], float, list[list[dict[str, Any]]]]:
    """Score malformed task-brief output as a forced full read."""
    full_text = str(
        candidate.get("original_text")
        or candidate.get("full_response")
        or candidate.get("content")
        or ""
    )
    full_read_session = copy.deepcopy(chat_history)
    full_read_session.append(
        {
            "role": "assistant",
            "content": full_text,
            "original_text": full_text,
            "format_error": True,
            "used_full_response": True,
        }
    )
    read_tokens = assistant_read_token_amount(full_read_session)

    rewards: dict[str, list[float]] = {}
    for metric_name in metric_names:
        if metric_name == "read_token_amount":
            value = read_tokens
        elif metric_name == "full_read_rate":
            value = 1.0
        else:
            value = 0.0
        rewards[metric_name] = [value] * num_samples

    rewards["MR"] = [
        sum(
            rewards[metric_name][sample_idx] * metric_weights[metric_idx]
            for metric_idx, metric_name in enumerate(metric_names)
        )
        for sample_idx in range(num_samples)
    ]
    score = float(np.mean(rewards["MR"])) if rewards["MR"] else 0.0
    sessions = [
        copy.deepcopy(full_read_session)
        for _ in range(num_samples)
    ]
    return rewards, score, sessions


def generate_multiturn_dataset(
    *,
    task_desc: str,
    single_turn_prompt: str,
    single_turn_completion: str,
    single_turn_metadata: dict[str, Any],
    metric_names: list[str],
    user_generation_kwargs: dict[str, Any],
    assistant_generation_kwargs: dict[str, Any],
    reward_generation_kwargs: dict[str, Any] | None = None,
    metric_weights: list[float] | None = None,
    add_system_prompt_ratio: float = 1.0,
    num_candidate_responses: int = 3,
    max_total_turns: int = 14,
    max_new_turns: int = 1,
    num_samples: int = 1,
    max_workers: int = 8,
    max_metric_workers: int = 8,
    assistant_mode: str = "brief",
    interaction_layer: str = "task_brief",
    prompt_profile: str | None = None,
) -> dict[str, Any]:
    """Sample, score, and select assistant candidates over multiple turns."""
    reward_generation_kwargs = reward_generation_kwargs or {}
    metric_weights = metric_weights or [1.0] * len(metric_names)
    if len(metric_weights) != len(metric_names):
        raise ValueError(
            "`metric_weights` length must equal `metric_names` length."
        )
    if num_candidate_responses < 1:
        raise ValueError("`num_candidate_responses` must be positive.")
    if num_samples < 1:
        raise ValueError("`num_samples` must be positive.")
    if max_total_turns < 1:
        raise ValueError("`max_total_turns` must be positive.")

    interaction_layer = normalize_interaction_layer(interaction_layer)
    has_task_brief = interaction_layer == "task_brief"
    simulator = ChatSessionSimulator()
    chat_history: list[dict[str, Any]] = []
    base_simulation_args = {
        "task_desc": task_desc,
        "single_turn_prompt": single_turn_prompt,
        "assistant_generation_kwargs": assistant_generation_kwargs,
        "user_generation_kwargs": user_generation_kwargs,
        "assistant_mode": assistant_mode,
        "interaction_layer": interaction_layer,
        "prompt_profile": prompt_profile,
    }

    sampled_data: dict[str, Any] = {
        "single_turn_prompt": single_turn_prompt,
        "single_turn_completion": single_turn_completion,
        "single_turn_metadata": single_turn_metadata,
        "turns": [],
    }

    initial_session = simulator.run_chat_simulation(
        **base_simulation_args,
        num_samples=1,
        chat_history=[],
        max_new_turns=1,
        max_workers=1,
        verbose=False,
    )[0]
    if not initial_session or initial_session[-1].get("role") != "user":
        raise RuntimeError("Initial user sampling did not produce a user message.")
    chat_history.append(copy.deepcopy(initial_session[-1]))

    while len(chat_history) < max_total_turns:
        candidate_histories = simulator.run_chat_simulation(
            **base_simulation_args,
            num_samples=num_candidate_responses,
            chat_history=chat_history,
            add_system_prompt_ratio=add_system_prompt_ratio,
            max_workers=max_workers,
            max_new_turns=1,
            verbose=False,
        )
        candidates = [
            copy.deepcopy(history[-1])
            for history in candidate_histories
        ]

        responses_with_scores: list[dict[str, Any]] = []
        scores: list[float] = []
        for candidate in candidates:
            original_text = str(
                candidate.get("original_text")
                or candidate.get("content")
                or ""
            )
            format_valid = (
                not candidate.get("format_error", False)
                and (
                    not has_task_brief
                    or is_interaction_layer_format(original_text)
                )
            )

            if not format_valid:
                rewards, score, sessions = _format_error_rewards(
                    chat_history=chat_history,
                    candidate=candidate,
                    metric_names=metric_names,
                    metric_weights=metric_weights,
                    num_samples=num_samples,
                )
            else:
                temporary_history = (
                    copy.deepcopy(chat_history)
                    + [copy.deepcopy(candidate)]
                )
                rewards, sessions = multiturn_aware_reward(
                    **base_simulation_args,
                    single_turn_completion=single_turn_completion,
                    metric_names=metric_names,
                    reward_generation_kwargs=reward_generation_kwargs,
                    metadata=single_turn_metadata,
                    metric_weights=metric_weights,
                    chat_history=temporary_history,
                    add_system_prompt_ratio=add_system_prompt_ratio,
                    max_new_turns=max_new_turns,
                    num_samples=num_samples,
                    max_workers=max_workers,
                    max_metric_workers=max_metric_workers,
                    return_details=True,
                    verbose=False,
                )
                score = float(np.mean(rewards["MR"]))

            if has_task_brief:
                response_record = {
                    "full_response": candidate.get("full_response", ""),
                    "task_brief": candidate.get("content", ""),
                    "original_text": original_text,
                    "score": score,
                    "sessions": sessions,
                    "rewards": rewards,
                }
            else:
                response_record = {
                    "completion": candidate.get("content", ""),
                    "score": score,
                    "sessions": sessions,
                    "rewards": rewards,
                }
            responses_with_scores.append(response_record)
            scores.append(score)

        sampled_data["turns"].append(
            {
                "prompt": strip_system_prompt(copy.deepcopy(chat_history)),
                "responses": responses_with_scores,
            }
        )

        best_idx = int(np.argmax(scores))
        best_candidate = candidates[best_idx]
        chat_history.append(copy.deepcopy(best_candidate))
        if len(chat_history) >= max_total_turns:
            break

        selected_session = max(
            responses_with_scores[best_idx]["sessions"],
            key=len,
        )
        if len(selected_session) <= len(chat_history):
            break

        selected_assistant = selected_session[len(chat_history) - 1]
        if selected_assistant.get("role") == "assistant":
            chat_history[-1].update(copy.deepcopy(selected_assistant))

        next_user = selected_session[len(chat_history)]
        if next_user.get("role") != "user":
            raise RuntimeError("Scored session did not produce a follow-up user.")
        chat_history.append(copy.deepcopy(next_user))
        if simulator._should_terminate_conversation(
            str(next_user.get("content", ""))
        ):
            break

    return sampled_data
