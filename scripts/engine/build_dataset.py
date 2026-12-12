#!/usr/bin/env python3

import argparse
import concurrent.futures
import hashlib
import json
import logging
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from tqdm import tqdm

import examples.metrics  # noqa: F401 - registers metrics on import
from backbriefing import api_stats
from backbriefing.synthetic import generate_multiturn_dataset
from examples.single_turn_ds import datasets_info


logger = logging.getLogger(__name__)


def _prompt_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _load_existing(output_path: Path, resume: bool) -> list[dict[str, Any]]:
    if not output_path.exists():
        return []
    if not resume:
        raise FileExistsError(
            f"{output_path} already exists; pass --resume to continue."
        )
    with output_path.open(encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, list):
        raise ValueError(f"Expected a JSON list in {output_path}.")
    return data


def build_dataset(args: argparse.Namespace) -> Path:
    api_stats.reset()
    dataset_info = datasets_info[args.dataset_name]
    dataset = dataset_info["class"]().to_hf_dataset()
    train = dataset["train"]
    if args.train_size > 0:
        train = train.select(range(min(args.train_size, len(train))))

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{args.dataset_name}_multiturn.json"
    sampled_data = _load_existing(output_path, args.resume)
    seen_hashes = {
        _prompt_hash(item["single_turn_prompt"])
        for item in sampled_data
    }
    pending_examples = [
        example
        for example in train
        if _prompt_hash(example["single_turn_prompt"]) not in seen_hashes
    ]

    prompt_profile = (
        dataset_info["prompt_profile"]
        if args.prompt_profile == "auto"
        else args.prompt_profile
    )
    with concurrent.futures.ThreadPoolExecutor(
        max_workers=args.max_gen_workers
    ) as executor:
        futures = {
            executor.submit(
                generate_multiturn_dataset,
                task_desc=dataset_info["task_desc"],
                single_turn_prompt=example["single_turn_prompt"],
                single_turn_completion=example["single_turn_completion"],
                single_turn_metadata=example["single_turn_metadata"],
                metric_names=args.metric_names,
                metric_weights=args.metric_weights,
                user_generation_kwargs=args.user_generation_kwargs,
                assistant_generation_kwargs=args.assistant_generation_kwargs,
                reward_generation_kwargs=args.reward_generation_kwargs,
                assistant_mode="brief",
                interaction_layer="task_brief",
                prompt_profile=prompt_profile,
                num_candidate_responses=args.num_candidate_responses,
                max_total_turns=args.max_total_turns,
                max_new_turns=args.max_new_turns,
                num_samples=args.num_samples,
                max_workers=args.max_workers,
                max_metric_workers=args.max_metric_workers,
                add_system_prompt_ratio=args.add_system_prompt_ratio,
            ): _prompt_hash(example["single_turn_prompt"])
            for example in pending_examples
        }

        for future in tqdm(
            concurrent.futures.as_completed(futures),
            total=len(futures),
            desc="Sampling conversations",
        ):
            prompt_hash = futures[future]
            try:
                result = future.result()
            except Exception:
                logger.exception("Sampling failed for prompt %s.", prompt_hash)
                continue

            sampled_data.append(result)
            seen_hashes.add(prompt_hash)
            with output_path.open("w", encoding="utf-8") as handle:
                json.dump(sampled_data, handle, indent=2)

    print(json.dumps(api_stats.get_stats(), indent=2))
    return output_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Sample and score multi-turn conversations."
    )
    parser.add_argument("--dataset_name", choices=sorted(datasets_info), required=True)
    parser.add_argument("--metric_names", nargs="+", required=True)
    parser.add_argument("--metric_weights", type=float, nargs="+", required=True)
    parser.add_argument("--user_generation_kwargs", type=json.loads, required=True)
    parser.add_argument("--assistant_generation_kwargs", type=json.loads, required=True)
    parser.add_argument("--reward_generation_kwargs", type=json.loads, required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--train_size", type=int, default=0)
    parser.add_argument("--num_candidate_responses", type=int, default=3)
    parser.add_argument("--max_total_turns", type=int, default=14)
    parser.add_argument("--max_new_turns", type=int, default=1)
    parser.add_argument("--num_samples", type=int, default=1)
    parser.add_argument("--max_gen_workers", type=int, default=8)
    parser.add_argument("--max_workers", type=int, default=8)
    parser.add_argument("--max_metric_workers", type=int, default=8)
    parser.add_argument("--add_system_prompt_ratio", type=float, default=1.0)
    parser.add_argument(
        "--prompt_profile",
        choices=["auto", "code", "writing"],
        default="auto",
    )
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    load_dotenv(".env")
    build_dataset(parse_args())
