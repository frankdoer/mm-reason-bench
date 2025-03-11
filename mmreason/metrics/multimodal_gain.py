"""Multimodal Gain (MG) and Multimodal Leakage (ML) metrics.

MG measures how much performance improves when the model has access to
all modalities vs text-only. ML measures how much a text-only model can
"cheat" by exploiting dataset biases without actually perceiving media.
"""

from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

from .base import Metric


class MultimodalGainMetric(Metric):
    """Measures the gain from multimodal input over text-only baseline.

    MG = acc_multimodal - acc_text_only
    ML = acc_text_only - acc_random

    High MG = the model genuinely benefits from seeing/hearing the input.
    High ML = the benchmark has data leakage (can be solved without media).
    """

    def __init__(self, num_choices: int = 4):
        super().__init__("multimodal_gain")
        self.num_choices = num_choices
        self.random_baseline = 1.0 / num_choices

        # store paired results: (mm_correct, text_only_correct, category)
        self._paired_results: List[Tuple[bool, bool, str]] = []

    def update_paired(
        self,
        mm_correct: List[bool],
        text_only_correct: List[bool],
        categories: Optional[List[str]] = None,
    ):
        if categories is None:
            categories = ["overall"] * len(mm_correct)
        for mc, tc, cat in zip(mm_correct, text_only_correct, categories):
            self._paired_results.append((mc, tc, cat))

    def compute(self) -> Dict[str, float]:
        if not self._paired_results:
            return {"multimodal_gain": 0.0, "multimodal_leakage": 0.0}

        results = {}

        # overall
        mm_acc, to_acc = self._compute_pair_accuracy(self._paired_results)
        results["mm_accuracy"] = mm_acc
        results["text_only_accuracy"] = to_acc
        results["multimodal_gain"] = mm_acc - to_acc
        results["multimodal_leakage"] = max(0, to_acc - self.random_baseline)

        # MG ratio: normalized by potential improvement room
        room = 1.0 - to_acc
        results["mg_ratio"] = (mm_acc - to_acc) / room if room > 0 else 0.0

        # per category breakdown
        cat_groups = defaultdict(list)
        for item in self._paired_results:
            cat_groups[item[2]].append(item)

        for cat, items in sorted(cat_groups.items()):
            if cat == "overall":
                continue
            cat_mm, cat_to = self._compute_pair_accuracy(items)
            results[f"mg/{cat}"] = cat_mm - cat_to
            results[f"ml/{cat}"] = max(0, cat_to - self.random_baseline)

        return results

    @staticmethod
    def _compute_pair_accuracy(
        pairs: List[Tuple[bool, bool, str]]
    ) -> Tuple[float, float]:
        n = len(pairs)
        mm_correct = sum(1 for mc, _, _ in pairs if mc)
        to_correct = sum(1 for _, tc, _ in pairs if tc)
        return mm_correct / n, to_correct / n
