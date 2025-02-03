"""Standard accuracy metrics for multiple-choice evaluation."""

import re
from collections import defaultdict
from typing import Any, Dict, List, Optional

from .base import Metric


def extract_choice(text: str, num_choices: int = 4) -> Optional[int]:
    """Extract the selected choice index from model output.

    Tries multiple strategies:
    1. Direct letter match (A, B, C, D)
    2. Pattern like "The answer is X"
    3. First letter of the response
    """
    text = text.strip()
    labels = [chr(ord('A') + i) for i in range(num_choices)]

    # try "The answer is X" pattern
    pattern = r'[Tt]he\s+answer\s+is\s*[:\s]*([A-Z])'
    match = re.search(pattern, text)
    if match and match.group(1) in labels:
        return labels.index(match.group(1))

    # try direct single letter
    if len(text) == 1 and text.upper() in labels:
        return labels.index(text.upper())

    # try first character
    first = text[0].upper() if text else None
    if first in labels:
        return labels.index(first)

    # try finding any standalone letter
    for label in labels:
        if re.search(rf'\b{label}\b', text):
            return labels.index(label)

    return None


class AccuracyMetric(Metric):
    """Multiple-choice accuracy with category breakdown."""

    def __init__(self, categories: Optional[List[str]] = None):
        super().__init__("accuracy")
        self.categories = categories
        self._category_preds = defaultdict(list)
        self._category_refs = defaultdict(list)

    def update_with_categories(
        self,
        predictions: List[str],
        references: List[int],
        categories: List[str],
        num_choices: List[int],
    ):
        for pred, ref, cat, nc in zip(predictions, references, categories, num_choices):
            choice = extract_choice(pred, nc)
            self._predictions.append(choice)
            self._references.append(ref)
            self._category_preds[cat].append(choice)
            self._category_refs[cat].append(ref)

    def compute(self) -> Dict[str, float]:
        results = {}

        # overall
        correct = sum(
            1 for p, r in zip(self._predictions, self._references)
            if p is not None and p == r
        )
        total = len(self._references)
        results["accuracy"] = correct / total if total > 0 else 0.0
        results["total_samples"] = total
        results["parse_failures"] = sum(1 for p in self._predictions if p is None)

        # per category
        for cat in sorted(self._category_preds.keys()):
            preds = self._category_preds[cat]
            refs = self._category_refs[cat]
            cat_correct = sum(
                1 for p, r in zip(preds, refs) if p is not None and p == r
            )
            results[f"accuracy/{cat}"] = cat_correct / len(refs) if refs else 0.0

        return results
