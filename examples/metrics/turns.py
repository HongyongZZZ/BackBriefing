from typing import Any, Dict, List, Optional

from backbriefing.metric import SingleTurnOrChatMetric, BaseMetric
from backbriefing.prompts import TERMINATION_SIGNAL


@SingleTurnOrChatMetric.register_metric("turns")
class TurnsMetric(BaseMetric):
    """
    Counts interaction turns as non-terminal user messages.
    """

    def score(
        self,
        prompt: str,
        groundtruth: str,
        completion: Optional[str],
        messages: Optional[List[Dict[str, str]]] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> float:
        if messages is None:
            raise ValueError("`messages` must be provided for TurnsMetric.")

        turns = 0
        for message in messages:
            if message.get("role") != "user":
                continue
            if TERMINATION_SIGNAL in message.get("content", ""):
                break
            turns += 1

        return float(turns)
