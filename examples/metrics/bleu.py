from typing import Any, Dict, List, Optional

from nltk.translate.bleu_score import sentence_bleu

from backbriefing.metric import BaseMetric, SingleTurnOrChatMetric


@SingleTurnOrChatMetric.register_metric("bleu")
class BLEUMetric(BaseMetric):
    """Compute sentence-level BLEU for the extracted document."""

    def score(
        self,
        prompt: str,
        groundtruth: str,
        completion: Optional[str],
        messages: Optional[List[Dict[str, str]]] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> float:
        if completion is None:
            raise ValueError("`completion` must be provided.")
        return float(sentence_bleu([groundtruth], completion))
