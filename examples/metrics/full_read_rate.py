from typing import Any, Dict, List, Optional

from backbriefing.metric import SingleTurnOrChatMetric, BaseMetric


@SingleTurnOrChatMetric.register_metric("full_read_rate")
class FullReadRateMetric(BaseMetric):
    """
    Rate of assistant turns where the user inspected the assistant's full response.

    In conversations without an interaction layer, the assistant response shown to the user is
    already the full response, so the rate is 1.0 by definition.

    In interaction-layer conversations, assistant turns keep the visible layer
    in `content` and record inspection separately in `used_full_response`, so
    internal inspection details do not leak into later model context.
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
            raise ValueError("`messages` must be provided for FullReadRateMetric.")

        if (metadata or {}).get("interaction_layer", "none") == "none":
            return 1.0

        full_read_turns = 0
        readable_turns = 0

        for idx, message in enumerate(messages):
            if message.get("role") != "assistant":
                continue
            if message.get("format_error", False):
                readable_turns += 1
                full_read_turns += 1
                continue
            if not self._has_later_user_message(messages, idx):
                continue

            reference_text = message.get("original_text") or message.get("full_response")
            if not reference_text:
                continue

            readable_turns += 1
            if message.get("used_full_response", False) or message.get("content", "") == reference_text:
                full_read_turns += 1

        return float(full_read_turns / readable_turns) if readable_turns > 0 else 0.0

    @staticmethod
    def _has_later_user_message(messages: List[Dict[str, str]], current_idx: int) -> bool:
        return any(message.get("role") == "user" for message in messages[current_idx + 1:])
