# medium_dataset.py
from __future__ import annotations

import os
import random
from typing import List, Dict, Any
import tiktoken
from pathlib import Path
from datasets import load_dataset
from tqdm import tqdm

from backbriefing.datasets.single_turn import SingleTurnDataset

PROJECT_ROOT = Path(__file__).resolve().parents[2]

def num_tokens_from_string(string: str, encoding_name: str = "cl100k_base") -> int:
    """Returns the number of (approximated) tokens in a text string."""
    encoding = tiktoken.get_encoding(encoding_name)
    num_tokens = len(encoding.encode(string, disallowed_special=()))
    return num_tokens
    

class Medium(SingleTurnDataset):
    """
    Medium-Articles → SingleTurnDataset adaptor.

    • Keeps only articles ≤ `max_tokens` tokens.  
    • Freezes the test split to exactly match the old splitting logic
      under a baseline `test_anchor_train_ratio`.  
    • Expands train size according to `train_ratio` without changing
      that frozen test split.  
    • Each example exposes:
        prompt      – “Write an article … about <title>”
        completion  – the full article text
        split       – train / test
      plus metadata columns (url, authors, timestamp, tags, num_tokens).
    """
    def __init__(
        self,
        repo_id: str = os.environ.get(
            "MEDIUM_DATASET_PATH",
            str(PROJECT_ROOT / "datasets" / "medium_articles"),
        ),
        *,
        train_ratio: float = 0.2,
        test_ratio: float = 0.005,
        test_anchor_train_ratio: float = 0.020,
        max_tokens: int = 512,
        seed: int = 42,
    ):
        self.train_ratio = train_ratio
        self.test_ratio = test_ratio
        self.test_anchor_train_ratio = test_anchor_train_ratio
        self.max_tokens = max_tokens
        self.seed = seed

        raw = load_dataset(repo_id)
        processed = self._preprocess(raw)
        super().__init__(processed, eval_ratio=test_ratio, seed=seed)  # eval_ratio unused because we set `split`

    # ------------------------------------------------------------------ #
    # helpers                                                            #
    # ------------------------------------------------------------------ #
    def _preprocess(self, raw_ds) -> List[Dict[str, Any]]:
        # The HF repo has a single 'train' split containing all articles.
        full = [row for row in raw_ds["train"] if row.get("timestamp") is not None]

        # Sort by timestamp so “most recent” = tail of the list
        full.sort(key=lambda x: x["timestamp"])

        n_total = len(full)
        n_test = int(n_total * self.test_ratio)
        n_train = int(n_total * self.train_ratio)
        n_anchor_train = int(n_total * self.test_anchor_train_ratio)

        # Freeze test_set to exactly match the old logic under the
        # baseline anchor train ratio.
        anchor_window = n_anchor_train + n_test
        anchor_recent = full[-anchor_window:] if anchor_window > 0 else []
        anchor_recent = list(anchor_recent)
        random.Random(self.seed).shuffle(anchor_recent)
        test_set = anchor_recent[:n_test]

        test_ids = {id(row) for row in test_set}
        train_pool = [row for row in full if id(row) not in test_ids]

        n_train = min(n_train, len(train_pool))
        train_set = train_pool[-n_train:] if n_train > 0 else []
        random.Random(self.seed).shuffle(train_set)

        selected = test_set + train_set

        split_map = {id(row): "test" for row in test_set}
        split_map.update({id(row): "train" for row in train_set})

        examples: List[Dict[str, Any]] = []
        for row in tqdm(selected, desc="Processing Medium articles"):
            tokens = num_tokens_from_string(row["text"])
            if tokens > self.max_tokens:
                continue

            title = row["title"]
            prompt = f"Please write an article in less than 500 words about:\n\n{title}\n\n{row['text']}"

            examples.append(
                {
                    # Required columns
                    "prompt": prompt,
                    "completion": row["text"],
                    "split": split_map[id(row)],
                    # Metadata columns
                    "url": row.get("url"),
                    "authors": row.get("authors"),
                    "timestamp": row.get("timestamp"),
                    "tags": row.get("tags"),
                    "num_tokens": tokens,
                }
            )

        return examples
