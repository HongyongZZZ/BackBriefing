"""Runtime configuration shared by the inference modules."""

from __future__ import annotations

import logging
import os
import threading

import litellm


__version__ = "0.1.0"
ENABLE_BACKBRIEFING_LOGGING = os.getenv(
    "ENABLE_BACKBRIEFING_LOGGING",
    "1",
).lower() in {"1", "true", "yes", "on"}

litellm.request_timeout = 1200
litellm.disable_cache()
logging.getLogger("LiteLLM").setLevel(logging.CRITICAL)


class APIStats:
    """Thread-safe API call counter."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.reset()

    def inc_user(self, count: int = 1) -> None:
        with self._lock:
            self.user_api_calls += count

    def inc_assistant(self, count: int = 1) -> None:
        with self._lock:
            self.assistant_api_calls += count

    def get_stats(self) -> dict[str, int]:
        with self._lock:
            return {
                "user_api_calls": self.user_api_calls,
                "assistant_api_calls": self.assistant_api_calls,
            }

    def reset(self) -> None:
        with self._lock:
            self.user_api_calls = 0
            self.assistant_api_calls = 0


api_stats = APIStats()
