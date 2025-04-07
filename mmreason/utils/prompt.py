"""Prompt formatting utilities."""

from typing import Any, Dict, List, Optional


SYSTEM_PROMPTS = {
    "default": "You are a helpful assistant that answers multiple-choice questions.",
    "reasoning": (
        "You are an expert at multimodal reasoning. Analyze the given inputs "
        "carefully before selecting your answer."
    ),
    "concise": "Answer with just the letter of your choice.",
}


def format_choices(choices: List[str], style: str = "letter") -> str:
    """Format answer choices.

    Args:
        choices: List of choice texts
        style: 'letter' (A. B. C.) or 'number' (1. 2. 3.)
    """
    if style == "letter":
        labels = [chr(ord("A") + i) for i in range(len(choices))]
    elif style == "number":
        labels = [str(i + 1) for i in range(len(choices))]
    else:
        raise ValueError(f"Unknown choice style: {style}")

    return "\n".join(f"{l}. {c}" for l, c in zip(labels, choices))


def build_conversation(
    prompt: str,
    system_prompt: Optional[str] = None,
    image_placeholder: bool = False,
) -> List[Dict[str, str]]:
    """Build a conversation-format message list."""
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})

    content = prompt
    if image_placeholder:
        content = "[Image]\n" + content

    messages.append({"role": "user", "content": content})
    return messages
