"""Base metric interface."""

from abc import ABC, abstractmethod
from typing import Any, Dict, List


class Metric(ABC):
    """Base class for all evaluation metrics."""

    def __init__(self, name: str):
        self.name = name
        self._predictions = []
        self._references = []

    def update(self, predictions: List[Any], references: List[Any]):
        self._predictions.extend(predictions)
        self._references.extend(references)

    @abstractmethod
    def compute(self) -> Dict[str, float]:
        pass

    def reset(self):
        self._predictions = []
        self._references = []

    def __repr__(self):
        return f"{self.__class__.__name__}(name={self.name})"
