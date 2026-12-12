#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
from dotenv import load_dotenv
from tqdm import tqdm

import examples.metrics  # noqa: F401 - registers metrics on import
from backbriefing.reward import multiturn_aware_reward
from backbriefing.simulation import ChatSessionSimulator
from examples.single_turn_ds import datasets_info


logger = logging.getLogger(__name__)

MODE_CONFIG = {
    "base": ("base", "none"),
    "proactive": ("proactive", "none"),
    "brief": ("brief", "task_brief"),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate base, proactive, or brief inference.",
    )
    parser.add_argument("--dataset_name", choices=sorted(datasets_info), required=True)
    parser.add_argument("--condition", choices=sorted(MODE_CONFIG), required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--eval_metric_names", nargs="+", required=True)
    parser.add_argument("--user_generation_kwargs", type=json.loads, required=True)
    parser.add_argument("--assistant_generation_kwargs", type=json.loads, required=True)
    parser.add_argument("--eval_generation_kwargs", type=json.loads, required=True)
    parser.add_argument("--eval_size", type=int, default=100)
    parser.add_argument("--eval_indices", default="")
    parser.add_argument("--random_eval_seed", type=int)
    parser.add_argument("--max_turns", type=int, default=14)
    parser.add_argument("--max_workers", type=int, default=16)
    parser.add_argument("--max_metric_workers", type=int, default=8)
    parser.add_argument(
        "--prompt_profile",
        choices=["auto", "code", "writing"],
        default="auto",
    )
    return parser.parse_args()


def select_test_set(dataset: Any, args: argparse.Namespace) -> Any:
    test_set = dataset["test"]
    if args.eval_indices:
        indices = [
            int(value.strip())
            for value in args.eval_indices.split(",")
            if value.strip()
        ]
        return test_set.select(indices)
    if args.eval_size <= 0:
        return test_set

    sample_size = min(args.eval_size, len(test_set))
    if args.random_eval_seed is None:
        return test_set.select(range(sample_size))

    random = np.random.default_rng(args.random_eval_seed)
    indices = sorted(
        random.choice(len(test_set), size=sample_size, replace=False).tolist()
    )
    return test_set.select(indices)


def process_example(
    index: int,
    example: dict[str, Any],
    task_desc: str,
    prompt_profile: str,
    args: argparse.Namespace,
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    assistant_mode, interaction_layer = MODE_CONFIG[args.condition]
    simulation_kwargs = {
        "assistant_generation_kwargs": args.assistant_generation_kwargs,
        "user_generation_kwargs": args.user_generation_kwargs,
        "assistant_mode": assistant_mode,
        "interaction_layer": interaction_layer,
        "prompt_profile": prompt_profile,
    }

    try:
        chat_history = ChatSessionSimulator().run_chat_simulation(
            task_desc=task_desc,
            single_turn_prompt=example["single_turn_prompt"],
            chat_history=None,
            num_samples=1,
            max_new_turns=args.max_turns,
            add_system_prompt_ratio=(
                1.0 if assistant_mode in {"proactive", "brief"} else 0.0
            ),
            max_workers=1,
            verbose=False,
            **simulation_kwargs,
        )[0]
        metrics = multiturn_aware_reward(
            task_desc=task_desc,
            single_turn_prompt=example["single_turn_prompt"],
            single_turn_completion=example["single_turn_completion"],
            metadata=example["single_turn_metadata"],
            metric_names=args.eval_metric_names,
            metric_weights=[0.0] * len(args.eval_metric_names),
            reward_generation_kwargs=args.eval_generation_kwargs,
            chat_history=chat_history,
            num_samples=1,
            max_new_turns=0,
            max_workers=1,
            max_metric_workers=args.max_metric_workers,
            **simulation_kwargs,
        )
    except Exception as exc:
        raise RuntimeError(f"Sample {index} failed.") from exc

    means = {
        name: float(np.mean(values))
        for name, values in metrics.items()
        if name != "MR"
    }
    return means, chat_history


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    dataset_info = datasets_info[args.dataset_name]
    prompt_profile = (
        dataset_info["prompt_profile"]
        if args.prompt_profile == "auto"
        else args.prompt_profile
    )
    dataset = dataset_info["class"]().to_hf_dataset()
    test_set = select_test_set(dataset, args)
    logger.info(
        "Evaluating %s/%s on %s samples.",
        args.condition,
        args.dataset_name,
        len(test_set),
    )

    results: list[tuple[dict[str, float], list[dict[str, Any]]] | None] = [
        None
    ] * len(test_set)
    with ThreadPoolExecutor(max_workers=args.max_workers) as executor:
        futures = {
            executor.submit(
                process_example,
                index,
                example,
                dataset_info["task_desc"],
                prompt_profile,
                args,
            ): index
            for index, example in enumerate(test_set)
        }
        for future in tqdm(
            as_completed(futures),
            total=len(futures),
            desc="Evaluating",
        ):
            index = futures[future]
            try:
                results[index] = future.result()
            except Exception:
                logger.exception("Sample %s failed.", index)

    valid_results = [result for result in results if result is not None]
    if not valid_results:
        raise RuntimeError("All evaluation samples failed.")

    averages = {
        metric_name: float(
            np.mean([result[0][metric_name] for result in valid_results])
        )
        for metric_name in args.eval_metric_names
    }
    summary = {
        **averages,
        "condition": args.condition,
        "dataset_name": args.dataset_name,
        "successful_samples": len(valid_results),
        "requested_samples": len(test_set),
    }
    (args.output_dir / "eval_results.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    (args.output_dir / "eval_details.json").write_text(
        json.dumps(valid_results, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    load_dotenv(".env")
    main()
