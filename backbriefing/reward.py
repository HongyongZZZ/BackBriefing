from __future__ import annotations

import logging
import statistics
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Sequence

from backbriefing.metric import SingleTurnOrChatMetric
from backbriefing.simulation import ChatSessionSimulator
from backbriefing.utils.format import normalize_interaction_layer
from backbriefing.utils.template import strip_system_prompt


logger = logging.getLogger(__name__)


def _score_one_metric(
    metric_name: str,
    messages: list[dict[str, Any]],
    metric_kwargs: dict[str, Any],
    prompt: str,
    completion: str,
    metadata: dict[str, Any] | None,
    interaction_layer: str,
) -> float:
    metric = SingleTurnOrChatMetric(signature=metric_name, **metric_kwargs)
    return metric(
        messages=messages,
        single_turn_prompt=prompt,
        single_turn_completion=completion,
        metadata=metadata,
        interaction_layer=interaction_layer,
    )


def _log_reward_summary(rewards: dict[str, list[float]]) -> None:
    rows = []
    for metric_name, values in rewards.items():
        mean = statistics.mean(values)
        deviation = statistics.stdev(values) if len(values) > 1 else 0.0
        rows.append((metric_name, f"{mean:.3f}", f"{deviation:.3f}"))

    try:
        from tabulate import tabulate

        table = "\n" + tabulate(
            rows,
            headers=("Metric", "Mean", "Std"),
            tablefmt="github",
        )
    except ImportError:
        table = "\n" + "\n".join(
            f"{name}: mean={mean}, std={deviation}"
            for name, mean, deviation in rows
        )
    logger.info("Reward statistics:%s", table)


def multiturn_aware_reward(
    *,
    task_desc: str,
    single_turn_prompt: str,
    single_turn_completion: str,
    metric_names: Sequence[str],
    reward_generation_kwargs: dict[str, Any] | None = None,
    metadata: dict[str, Any] | None = None,
    metric_weights: Sequence[float] | None = None,
    max_metric_workers: int = 16,
    return_details: bool = False,
    interaction_layer: str = "none",
    **chat_simulation_kwargs: Any,
) -> dict[str, list[float]] | tuple[
    dict[str, list[float]],
    list[list[dict[str, Any]]],
]:
    """Generate conversations and score each one with the requested metrics."""
    reward_generation_kwargs = reward_generation_kwargs or {}
    metric_weights = metric_weights or [1.0] * len(metric_names)
    if len(metric_weights) != len(metric_names):
        raise ValueError("`metric_weights` length must equal `metric_names` length.")

    interaction_layer = normalize_interaction_layer(
        chat_simulation_kwargs.get("interaction_layer", interaction_layer)
    )
    chat_simulation_kwargs["interaction_layer"] = interaction_layer
    sessions = ChatSessionSimulator().run_chat_simulation(
        task_desc=task_desc,
        single_turn_prompt=single_turn_prompt,
        **chat_simulation_kwargs,
    )
    sessions = [strip_system_prompt(session) for session in sessions]

    rewards = {
        metric_name: [0.0] * len(sessions)
        for metric_name in metric_names
    }
    rewards["MR"] = [0.0] * len(sessions)

    with ThreadPoolExecutor(max_workers=max_metric_workers) as executor:
        futures = {}
        for session_index, messages in enumerate(sessions):
            for metric_index, metric_name in enumerate(metric_names):
                future = executor.submit(
                    _score_one_metric,
                    metric_name,
                    messages,
                    reward_generation_kwargs,
                    single_turn_prompt,
                    single_turn_completion,
                    metadata,
                    interaction_layer,
                )
                futures[future] = (session_index, metric_index, metric_name)

        for future in as_completed(futures):
            session_index, _, metric_name = futures[future]
            rewards[metric_name][session_index] = future.result()

    for session_index in range(len(sessions)):
        rewards["MR"][session_index] = sum(
            rewards[metric_name][session_index] * metric_weights[metric_index]
            for metric_index, metric_name in enumerate(metric_names)
        )

    _log_reward_summary(rewards)
    if return_details:
        return rewards, sessions
    return rewards
