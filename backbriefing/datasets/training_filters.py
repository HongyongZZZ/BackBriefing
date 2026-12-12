from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from typing import Any, Iterable, Sequence

from backbriefing.prompts import get_task_brief_system_prompt


REQUIRED_BRIEF_HEADINGS = (
    "Task Advancement",
    "User-Concern Checklist",
    "Next Step Suggestions",
)
MEDIUM_QUALITY_THRESHOLD = 0
BIGCODEBENCH_QUALITY_THRESHOLD = 0
FULL_READ_RATE_UPPER = 0.0
MINIMUM_GAP = 0.0
QUALITY_FILTERS = {
    "medium": ("document->bleu", MEDIUM_QUALITY_THRESHOLD, "writing"),
    "bigcodebench": (
        "code->pass_rate",
        BIGCODEBENCH_QUALITY_THRESHOLD,
        "code",
    ),
}

LEVEL_TWO_RE = re.compile(r"^##(?!#).*?$", re.MULTILINE)
LEVEL_THREE_RE = re.compile(r"^###(?!#)\s+(.+?)\s*$", re.MULTILINE)
FULL_HEADING_RE = re.compile(r"^## full_response\s*$", re.MULTILINE)
BRIEF_HEADING_RE = re.compile(r"^## task_brief\s*$", re.MULTILINE)


@dataclass(frozen=True)
class FilterResult:
    records: list[dict[str, Any]]
    stats: dict[str, int]


def normalize_text(text: Any) -> str:
    """Normalize surrounding whitespace without changing content."""
    return "\n".join(
        line.rstrip()
        for line in str(text or "").strip().splitlines()
    )


def parse_original_text(text: Any) -> tuple[str, str] | None:
    """Parse exactly one full-response section followed by one task brief."""
    text = str(text or "").strip()
    full_matches = list(FULL_HEADING_RE.finditer(text))
    brief_matches = list(BRIEF_HEADING_RE.finditer(text))
    if (
        len(full_matches) != 1
        or len(brief_matches) != 1
        or len(LEVEL_TWO_RE.findall(text)) != 2
        or full_matches[0].start() >= brief_matches[0].start()
        or text[:full_matches[0].start()].strip()
    ):
        return None

    full_response = text[
        full_matches[0].end():brief_matches[0].start()
    ].strip()
    task_brief = text[brief_matches[0].end():].strip()
    if not full_response or not task_brief:
        return None
    return full_response, task_brief


def is_clean_response(response: dict[str, Any]) -> bool:
    """Check canonical task-brief formatting and stored-field consistency."""
    parsed = parse_original_text(response.get("original_text"))
    if parsed is None:
        return False

    parsed_full, parsed_brief = parsed
    full_response = str(response.get("full_response") or "").strip()
    task_brief = str(response.get("task_brief") or "").strip()
    brief_headings = tuple(
        match.group(1).strip()
        for match in LEVEL_THREE_RE.finditer(task_brief)
    )
    return (
        normalize_text(parsed_full) == normalize_text(full_response)
        and normalize_text(parsed_brief) == normalize_text(task_brief)
        and brief_headings == REQUIRED_BRIEF_HEADINGS
    )


def preserve_prompt_format(
    prompt: Sequence[dict[str, Any]],
) -> list[dict[str, str]] | None:
    """Preserve full task-brief assistant messages in a sampled prompt."""
    preserved: list[dict[str, str]] = []
    for message in prompt:
        role = str(message.get("role") or "")
        if role == "assistant":
            original_text = str(message.get("original_text") or "").strip()
            if parse_original_text(original_text) is None:
                return None
            preserved.append({"role": role, "content": original_text})
        else:
            preserved.append(
                {"role": role, "content": str(message.get("content") or "")}
            )
    return preserved


def build_sft_records(
    conversations: Iterable[dict[str, Any]],
    *,
    dataset_name: str,
    quality_threshold: float | None = None,
    full_read_rate_upper: float = FULL_READ_RATE_UPPER,
) -> FilterResult:
    """Build one latest, high-quality task-brief SFT row per conversation."""
    metric_name, default_threshold, prompt_profile = _quality_filter(dataset_name)
    threshold = default_threshold if quality_threshold is None else quality_threshold
    stats: Counter[str] = Counter()
    records: list[dict[str, Any]] = []

    for conversation in conversations:
        best: tuple[int, float, list[dict[str, str]], dict[str, Any]] | None = None
        for turn_index, turn in enumerate(conversation.get("turns", [])):
            stats["turns_total"] += 1
            prompt = preserve_prompt_format(turn.get("prompt", []))
            responses = turn.get("responses", [])
            stats["responses_total"] += len(responses)
            if prompt is None:
                stats["drop_invalid_history"] += len(responses)
                continue

            for response in responses:
                if not is_clean_response(response):
                    stats["drop_invalid_response"] += 1
                    continue
                if not _has_numeric_score(response):
                    stats["drop_missing_score"] += 1
                    continue
                quality = _reward_mean(response, metric_name)
                if quality is None or quality < threshold:
                    stats["drop_quality"] += 1
                    continue
                full_read_rate = _reward_mean(response, "full_read_rate")
                if full_read_rate is None:
                    stats["drop_missing_full_read_rate"] += 1
                    continue
                if (
                    full_read_rate_upper > 0
                    and full_read_rate >= full_read_rate_upper
                ):
                    stats["drop_full_read_rate"] += 1
                    continue

                score = _numeric_score(response)
                candidate = (turn_index, score, prompt, response)
                if best is None or candidate[:2] > best[:2]:
                    best = candidate

        if best is None:
            stats["conversations_dropped"] += 1
            continue

        _, _, prompt, response = best
        messages = _with_brief_system_prompt(prompt, prompt_profile)
        messages.append(
            {
                "role": "assistant",
                "content": str(response["original_text"]).strip(),
            }
        )
        records.append({"messages": messages})
        stats["conversations_kept"] += 1

    return FilterResult(records, dict(stats))


def build_dpo_records(
    conversations: Iterable[dict[str, Any]],
    *,
    dataset_name: str,
    minimum_gap: float = MINIMUM_GAP,
) -> FilterResult:
    """Build strict task-brief DPO pairs from best/worst turn candidates."""
    _, _, prompt_profile = _quality_filter(dataset_name)
    stats: Counter[str] = Counter()
    records: list[dict[str, Any]] = []

    for conversation in conversations:
        for turn in conversation.get("turns", []):
            stats["turns_total"] += 1
            prompt = preserve_prompt_format(turn.get("prompt", []))
            responses = turn.get("responses", [])
            stats["responses_total"] += len(responses)
            if prompt is None:
                stats["drop_invalid_history"] += len(responses)
                continue

            clean_responses = [
                response
                for response in responses
                if is_clean_response(response) and _has_numeric_score(response)
            ]
            stats["drop_invalid_response"] += sum(
                not is_clean_response(response) for response in responses
            )
            stats["drop_missing_score"] += sum(
                is_clean_response(response) and not _has_numeric_score(response)
                for response in responses
            )
            if len(clean_responses) < 2:
                stats["drop_insufficient_candidates"] += 1
                continue

            clean_responses.sort(key=_numeric_score, reverse=True)
            chosen = clean_responses[0]
            rejected = clean_responses[-1]
            if _numeric_score(chosen) - _numeric_score(rejected) < minimum_gap:
                stats["drop_score_gap"] += 1
                continue

            messages = _with_brief_system_prompt(prompt, prompt_profile)
            messages.append(
                {
                    "role": "assistant",
                    "content": str(chosen["original_text"]).strip(),
                }
            )
            records.append(
                {
                    "messages": messages,
                    "rejected_response": str(rejected["original_text"]).strip(),
                }
            )
            stats["pairs_kept"] += 1

    return FilterResult(records, dict(stats))


def _quality_filter(dataset_name: str) -> tuple[str, float, str]:
    try:
        return QUALITY_FILTERS[dataset_name]
    except KeyError as exc:
        choices = ", ".join(sorted(QUALITY_FILTERS))
        raise ValueError(f"dataset_name must be one of: {choices}.") from exc


def _reward_mean(
    response: dict[str, Any],
    metric_name: str,
) -> float | None:
    values = response.get("rewards", {}).get(metric_name)
    if not isinstance(values, list):
        values = [values]
    numeric = [
        float(value)
        for value in values
        if isinstance(value, (int, float)) and not isinstance(value, bool)
    ]
    return sum(numeric) / len(numeric) if numeric else None


def _numeric_score(response: dict[str, Any]) -> float:
    return float(response["score"])


def _has_numeric_score(response: dict[str, Any]) -> bool:
    score = response.get("score")
    return isinstance(score, (int, float)) and not isinstance(score, bool)


def _with_brief_system_prompt(
    prompt: list[dict[str, str]],
    prompt_profile: str,
) -> list[dict[str, str]]:
    messages = [dict(message) for message in prompt]
    if not messages or messages[0].get("role") != "system":
        messages.insert(
            0,
            {
                "role": "system",
                "content": get_task_brief_system_prompt(prompt_profile),
            },
        )
    return messages
