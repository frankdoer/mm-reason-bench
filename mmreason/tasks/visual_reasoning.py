"""Visual reasoning task — questions that require image understanding."""

from typing import Any, Dict, List

from .base import Task


class VisualReasoningTask(Task):
    """Evaluation task for questions requiring visual perception and reasoning.

    Covers spatial understanding, object relationships, scene interpretation,
    and visual-textual alignment.
    """

    name = "visual_reasoning"
    required_modalities = ["image", "text"]

    PROMPT_TEMPLATE = (
        "Look at the image carefully and answer the following question.\n\n"
        "Question: {question}\n\n"
        "{choices_text}\n\n"
        "Answer with the letter of your choice (A, B, C, or D)."
    )

    PROMPT_TEMPLATE_COT = (
        "Look at the image carefully and answer the following question.\n\n"
        "Question: {question}\n\n"
        "{choices_text}\n\n"
        "Think step by step, then provide your final answer as a single letter."
    )

    def __init__(self, use_cot: bool = False):
        self.use_cot = use_cot

    def format_prompt(self, sample: Dict[str, Any]) -> str:
        choices = sample["choices"]
        labels = [chr(ord('A') + i) for i in range(len(choices))]
        choices_text = "\n".join(
            f"{label}. {choice}" for label, choice in zip(labels, choices)
        )

        template = self.PROMPT_TEMPLATE_COT if self.use_cot else self.PROMPT_TEMPLATE
        return template.format(
            question=sample["question"],
            choices_text=choices_text,
        )

    def evaluate(
        self, prediction: str, reference: int, choices: List[str]
    ) -> Dict[str, Any]:
        from ..metrics.accuracy import extract_choice

        pred_idx = extract_choice(prediction, len(choices))
        correct = pred_idx == reference if pred_idx is not None else False

        return {
            "correct": correct,
            "predicted": pred_idx,
            "reference": reference,
            "parse_success": pred_idx is not None,
        }
