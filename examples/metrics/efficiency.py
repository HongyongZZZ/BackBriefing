# token_amount_metric.py
from typing import Any, Dict, List, Optional

from backbriefing.metric import SingleTurnOrChatMetric, BaseMetric
from backbriefing.utils.read_tokens import (
    assistant_read_token_amount,
    num_tokens_from_string,
)


@SingleTurnOrChatMetric.register_metric("read_token_amount")
class TokenAmountMetric(BaseMetric):
    """
    Counts assistant / user tokens (in k-tokens) and dialogue turns.
    """

    def __init__(self, encoding_name: str = "cl100k_base"):
        self.encoding_name = encoding_name

    def score(
        self,
        prompt: str,
        groundtruth: str,
        completion: Optional[str],
        messages: Optional[List[Dict[str, str]]] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, float]:
        if messages is None:
            raise ValueError("`messages` must be provided for TokenAmountMetric.")

        user_text = " ".join(m["content"] for m in messages if m["role"] == "user")

        full_results =  {
            "num_tokens_read(k)": assistant_read_token_amount(
                messages,
                self.encoding_name,
            ),
            "num_tokens_typed(k)": num_tokens_from_string(user_text, self.encoding_name) / 1000.0,
            "num_turns": float(len(messages) // 2),
        }
        return full_results["num_tokens_read(k)"]


@SingleTurnOrChatMetric.register_metric("reply_token_amount")
class UserTokenAmountMetric(BaseMetric):
    """
    Counts user reply tokens in k-tokens.
    """

    def __init__(self, encoding_name: str = "cl100k_base"):
        self.encoding_name = encoding_name

    def score(
        self,
        prompt: str,
        groundtruth: str,
        completion: Optional[str],
        messages: Optional[List[Dict[str, str]]] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, float]:
        if messages is None:
            raise ValueError("`messages` must be provided for UserTokenAmountMetric.")

        user_text = " ".join(m["content"] for m in messages if m["role"] == "user")
        return num_tokens_from_string(user_text, self.encoding_name) / 1000.0
