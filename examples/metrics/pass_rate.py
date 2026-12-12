from typing import Any, Dict, List, Optional

from backbriefing.metric import BaseMetric, SingleTurnOrChatMetric


@SingleTurnOrChatMetric.register_metric("pass_rate")
class PassRateMetric(BaseMetric):
    """Execute generated code against the BigCodeBench tests."""

    def score(
        self,
        prompt: str,
        groundtruth: str,
        completion: str,
        messages: Optional[List[Dict[str, str]]],
        metadata: Optional[Dict[str, Any]] = None,
    ) -> float:
        if completion is None:
            raise ValueError("`completion` must be provided.")
        if metadata is None:
            raise ValueError("BigCodeBench metadata must be provided.")

        from bigcodebench.eval import untrusted_check

        result = untrusted_check(
            completion,
            metadata["test"],
            metadata["entry_point"],
            max_as_limit=300 * 1024,
            max_data_limit=300 * 1024,
            max_stack_limit=300 * 1024,
            min_time_limit=60,
            gt_time_limit=60,
        )
        return float(result[0] == "pass")
