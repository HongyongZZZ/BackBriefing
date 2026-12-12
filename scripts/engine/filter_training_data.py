#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from backbriefing.datasets.training_filters import (
    FULL_READ_RATE_UPPER,
    MINIMUM_GAP,
    FilterResult,
    build_dpo_records,
    build_sft_records,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Filter sampled task-brief data into SFT/DPO JSONL.",
    )
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument(
        "--dataset_name",
        choices=["medium", "bigcodebench"],
        required=True,
    )
    parser.add_argument(
        "--format",
        choices=["sft", "dpo", "both"],
        default="both",
    )
    parser.add_argument("--quality_threshold", type=float)
    parser.add_argument(
        "--full_read_rate_upper",
        type=float,
        default=FULL_READ_RATE_UPPER,
    )
    parser.add_argument(
        "--minimum_gap",
        type=float,
        default=MINIMUM_GAP,
    )
    return parser.parse_args()


def load_conversations(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, list):
        raise ValueError(f"Expected a JSON list in {path}.")
    return data


def write_jsonl(path: Path, result: FilterResult) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    with temporary_path.open("w", encoding="utf-8") as handle:
        for record in result.records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    temporary_path.replace(path)
    print(f"Wrote {len(result.records)} records to {path}")
    print(json.dumps(result.stats, ensure_ascii=False, indent=2, sort_keys=True))


def main() -> None:
    args = parse_args()
    conversations = load_conversations(args.input)

    if args.format in {"sft", "both"}:
        result = build_sft_records(
            conversations,
            dataset_name=args.dataset_name,
            quality_threshold=args.quality_threshold,
            full_read_rate_upper=args.full_read_rate_upper,
        )
        write_jsonl(args.output_dir / "sft.jsonl", result)

    if args.format in {"dpo", "both"}:
        result = build_dpo_records(
            conversations,
            dataset_name=args.dataset_name,
            minimum_gap=args.minimum_gap,
        )
        write_jsonl(args.output_dir / "dpo.jsonl", result)


if __name__ == "__main__":
    main()
