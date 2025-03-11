"""Cross-modal reasoning tasks — require integrating multiple modalities."""

from typing import Any, Dict, List

from .base import Task


class CrossModalReasoningTask(Task):
    """Tasks that require combining information from vision + audio + text.

    These samples are specifically designed so that no single modality
    is sufficient to answer correctly.
    """

    name = "cross_modal_reasoning"
    required_modalities = ["image", "audio", "text"]

    PROMPT_TEMPLATE = (
        "You are given an image and an audio clip. Use both to answer.\n\n"
        "Question: {question}\n\n"
        "{choices_text}\n\n"
        "Answer with the letter of your choice."
    )

    def format_prompt(self, sample: Dict[str, Any]) -> str:
        choices = sample["choices"]
        labels = [chr(ord('A') + i) for i in range(len(choices))]
        choices_text = "\n".join(
            f"{label}. {choice}" for label, choice in zip(labels, choices)
        )
        return self.PROMPT_TEMPLATE.format(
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


class ModalityAblationTask(Task):
    """Run same questions with different modality subsets to measure dependency.

    Used internally to compute multimodal gain — runs the same question
    once with all modalities and once with text-only.
    """

    name = "modality_ablation"
    required_modalities = ["text"]

    TEXT_ONLY_TEMPLATE = (
        "Answer the following question based on the text description only.\n\n"
        "Question: {question}\n\n"
        "{choices_text}\n\n"
        "Answer with a single letter."
    )

    def format_prompt(self, sample: Dict[str, Any]) -> str:
        choices = sample["choices"]
        labels = [chr(ord('A') + i) for i in range(len(choices))]
        choices_text = "\n".join(
            f"{label}. {choice}" for label, choice in zip(labels, choices)
        )
        return self.TEXT_ONLY_TEMPLATE.format(
            question=sample["question"],
            choices_text=choices_text,
        )

    def evaluate(
        self, prediction: str, reference: int, choices: List[str]
    ) -> Dict[str, Any]:
        from ..metrics.accuracy import extract_choice

        pred_idx = extract_choice(prediction, len(choices))
        return {
            "correct": pred_idx == reference if pred_idx is not None else False,
            "predicted": pred_idx,
            "reference": reference,
        }
