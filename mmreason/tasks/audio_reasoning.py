"""Audio reasoning tasks — questions requiring audio understanding."""

from typing import Any, Dict, List

from .base import Task


class AudioReasoningTask(Task):
    """Task for questions that require understanding audio content.

    Covers speech content understanding, speaker identification,
    sound event recognition, and audio-text alignment.
    """

    name = "audio_reasoning"
    required_modalities = ["audio", "text"]

    PROMPT_TEMPLATE = (
        "Listen to the audio clip and answer the following question.\n\n"
        "Question: {question}\n\n"
        "{choices_text}\n\n"
        "Answer with the letter of your choice."
    )

    def __init__(self, include_transcript: bool = False):
        self.include_transcript = include_transcript

    def format_prompt(self, sample: Dict[str, Any]) -> str:
        choices = sample["choices"]
        labels = [chr(ord('A') + i) for i in range(len(choices))]
        choices_text = "\n".join(
            f"{label}. {choice}" for label, choice in zip(labels, choices)
        )

        prompt = self.PROMPT_TEMPLATE.format(
            question=sample["question"],
            choices_text=choices_text,
        )

        # optionally inject transcript as auxiliary info
        if self.include_transcript and "transcript" in sample.get("metadata", {}):
            transcript = sample["metadata"]["transcript"]
            prompt = f"[Transcript: {transcript}]\n\n" + prompt

        return prompt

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
