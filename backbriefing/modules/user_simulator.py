import logging
from typing import Any

import litellm

from backbriefing import api_stats
from backbriefing.prompts import (
    TERMINATION_SIGNAL,
    USER_SIMULATOR_PROMPT,
)
from backbriefing.utils.extract_json_reliable import extract_json
from backbriefing.utils.template import parse_messages


logger = logging.getLogger(__name__)


class UserSimulator:
    """API-backed user simulator for base and proactive runs."""

    def __init__(
        self,
        task_desc: str = "",
        single_turn_prompt: str = "",
        num_retries: int = 10,
        **llm_kwargs: Any,
    ) -> None:
        self.task_desc = task_desc
        self.single_turn_prompt = single_turn_prompt
        self.num_retries = num_retries
        self.llm_kwargs = {
            "temperature": 1.0,
            "max_tokens": 1024,
            **llm_kwargs,
        }

        if "model" not in self.llm_kwargs:
            raise ValueError("Model name must be provided in llm_kwargs.")

    def __call__(self, messages: list[dict[str, str]]) -> str:
        prompt = USER_SIMULATOR_PROMPT.format(
            task_desc=self.task_desc,
            single_turn_prompt=self.single_turn_prompt,
            chat_history=parse_messages(messages, strip_sys_prompt=True),
            terminal_signal=TERMINATION_SIGNAL,
        )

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
                    "[UserSimulator] call or parse failed at retry %s: %s",
                    retry_idx + 1,
                    exc,
                )
                continue

            if isinstance(payload, list) and len(payload) == 1:
                payload = payload[0]
            if isinstance(payload, dict) and {"thought", "response"} <= payload.keys():
                response = str(payload["response"]).strip()
                if response:
                    return response

        raise RuntimeError(
            f"User simulation failed after {self.num_retries} retries."
        )
