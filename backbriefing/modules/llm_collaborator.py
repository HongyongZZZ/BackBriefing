from __future__ import annotations

import logging
from typing import Any

import litellm

from backbriefing import api_stats
from backbriefing.prompts import get_task_brief_system_prompt


logger = logging.getLogger(__name__)

ASSISTANT_MODE_ALIASES = {
    "none": "base",
    "proact": "proactive",
    "task_brief": "brief",
}
ASSISTANT_MODES = frozenset({"base", "proactive", "brief"})


def normalize_assistant_mode(mode: str) -> str:
    """Return the canonical assistant inference mode."""
    mode = ASSISTANT_MODE_ALIASES.get(mode, mode)
    if mode not in ASSISTANT_MODES:
        choices = ", ".join(sorted(ASSISTANT_MODES))
        raise ValueError(f"Assistant mode must be one of: {choices}.")
    return mode


class LLMCollaborator:
    """API-backed assistant for base, proactive, and brief modes."""

    def __init__(
        self,
        method: str = "base",
        num_retries: int = 10,
        prompt_profile: str | None = None,
        task_desc: str | None = None,
        **llm_kwargs: Any,
    ) -> None:
        self.method = normalize_assistant_mode(method)
        self.num_retries = num_retries
        self.prompt_profile = prompt_profile
        self.task_desc = task_desc
        self.llm_kwargs = {
            "temperature": 0.8,
            "max_tokens": 2048,
            **llm_kwargs,
        }
        if not self.llm_kwargs.get("model"):
            raise ValueError("Model name must be provided in llm_kwargs.")

    def __call__(self, messages: list[dict[str, str]]) -> str:
        if not messages or messages[-1].get("role") != "user":
            raise ValueError("Assistant generation requires a final user message.")

        request_messages = self._build_request_messages(messages)
        for retry_idx in range(self.num_retries):
            try:
                response = litellm.completion(
                    **self.llm_kwargs,
                    messages=request_messages,
                    num_retries=1,
                ).choices[0].message.content
                api_stats.inc_assistant()
                response = str(response or "").strip()
            except Exception as exc:
                logger.warning(
                    "Assistant call failed at retry %s/%s: %s",
                    retry_idx + 1,
                    self.num_retries,
                    exc,
                )
                continue

            if response:
                return response

        raise RuntimeError(
            f"Assistant generation failed after {self.num_retries} retries."
        )

    def _build_request_messages(
        self,
        messages: list[dict[str, str]],
    ) -> list[dict[str, str]]:
        request_messages = [dict(message) for message in messages]
        if self.method == "brief":
            if request_messages[0].get("role") != "system":
                request_messages.insert(
                    0,
                    {
                        "role": "system",
                        "content": get_task_brief_system_prompt(
                            self.prompt_profile,
                            self.task_desc,
                        ),
                    },
                )
        return request_messages
