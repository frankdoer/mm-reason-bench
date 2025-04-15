"""Reasoning depth metric — measures how many reasoning steps are needed."""

from collections import defaultdict
from typing import Any, Dict, List, Optional

from .base import Metric


REASONING_INDICATORS = [
    "because", "therefore", "since", "thus", "so",
    "first", "then", "next", "finally",
    "however", "but", "although", "despite",
    "if", "assuming", "given that",
    "compared to", "similar to", "unlike",
    "this means", "this implies", "we can see",
]


class ReasoningDepthMetric(Metric):
    """Analyze reasoning chain depth in model responses.

    Counts the number of reasoning steps/indicators in the model's
    chain-of-thought output. Useful for understanding whether models
    engage in genuine multi-step reasoning vs. pattern matching.
    """

    def __init__(self):
        super().__init__("reasoning_depth")
        self._responses: List[Dict[str, Any]] = []

    def update_responses(
        self,
        responses: List[str],
        correct: List[bool],
        difficulties: Optional[List[str]] = None,
    ):
        if difficulties is None:
            difficulties = ["unknown"] * len(responses)

        for resp, corr, diff in zip(responses, correct, difficulties):
            depth = self._estimate_depth(resp)
            self._responses.append({
                "response": resp,
                "correct": corr,
                "difficulty": diff,
                "depth": depth,
                "length": len(resp.split()),
            })

    def _estimate_depth(self, response: str) -> int:
        """Estimate reasoning chain depth from response text."""
        response_lower = response.lower()
        depth = 0
        for indicator in REASONING_INDICATORS:
            if indicator in response_lower:
                depth += 1

        # also count sentence transitions (rough proxy for steps)
        sentences = response.split(".")
        if len(sentences) > 3:
            depth += min(len(sentences) // 3, 5)

        return depth

    def compute(self) -> Dict[str, float]:
        if not self._responses:
            return {}

        results = {}
        depths = [r["depth"] for r in self._responses]
        results["avg_reasoning_depth"] = sum(depths) / len(depths)
        results["max_reasoning_depth"] = max(depths)

        # depth vs correctness correlation
        correct_depths = [r["depth"] for r in self._responses if r["correct"]]
        wrong_depths = [r["depth"] for r in self._responses if not r["correct"]]

        if correct_depths:
            results["avg_depth_correct"] = sum(correct_depths) / len(correct_depths)
        if wrong_depths:
            results["avg_depth_wrong"] = sum(wrong_depths) / len(wrong_depths)

        # per difficulty
        diff_groups = defaultdict(list)
        for r in self._responses:
            diff_groups[r["difficulty"]].append(r)

        for diff, items in sorted(diff_groups.items()):
            if diff == "unknown":
                continue
            d = [i["depth"] for i in items]
            results[f"depth/{diff}"] = sum(d) / len(d)

        return results
