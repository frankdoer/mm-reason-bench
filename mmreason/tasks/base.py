"""Base task interface."""

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional


class Task(ABC):
    """Abstract task for evaluation."""

    name: str = "base"
    required_modalities: List[str] = []

    @abstractmethod
    def format_prompt(self, sample: Dict[str, Any]) -> str:
        pass

    @abstractmethod
    def evaluate(
        self, prediction: str, reference: int, choices: List[str]
    ) -> Dict[str, Any]:
        pass
