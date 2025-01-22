"""Dataset module for MM-Reason-Bench.

Handles loading and preprocessing of multimodal reasoning samples.
Each sample contains question, answer choices, modality inputs,
and metadata about required reasoning capabilities.
"""

import json
import os
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np
from PIL import Image


class Modality(Enum):
    IMAGE = "image"
    AUDIO = "audio"
    TEXT = "text"
    VIDEO = "video"


class ReasoningType(Enum):
    SPATIAL = "spatial"
    TEMPORAL = "temporal"
    CAUSAL = "causal"
    COMPOSITIONAL = "compositional"
    ABSTRACT = "abstract"
    CROSS_MODAL = "cross_modal"


@dataclass
class Sample:
    """A single benchmark sample."""
    id: str
    question: str
    choices: List[str]
    answer: int  # index into choices
    modalities: List[Modality]
    reasoning_types: List[ReasoningType]
    difficulty: str  # easy, medium, hard
    image_path: Optional[str] = None
    audio_path: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def requires_vision(self) -> bool:
        return Modality.IMAGE in self.modalities

    @property
    def requires_audio(self) -> bool:
        return Modality.AUDIO in self.modalities

    @property
    def is_cross_modal(self) -> bool:
        return len(self.modalities) > 1


class MMReasonDataset:
    """Main dataset class for MM-Reason-Bench."""

    def __init__(
        self,
        data_dir: str,
        split: str = "test",
        modalities: Optional[List[str]] = None,
        max_samples: Optional[int] = None,
    ):
        self.data_dir = Path(data_dir)
        self.split = split
        self.filter_modalities = (
            [Modality(m) for m in modalities] if modalities else None
        )
        self.max_samples = max_samples

        self.samples: List[Sample] = []
        self._load()

    def _load(self):
        ann_file = self.data_dir / f"{self.split}.json"
        if not ann_file.exists():
            raise FileNotFoundError(
                f"Annotation file not found: {ann_file}. "
                f"Run scripts/download_data.sh first."
            )

        with open(ann_file) as f:
            raw = json.load(f)

        for item in raw:
            modalities = [Modality(m) for m in item["modalities"]]

            if self.filter_modalities:
                if not any(m in self.filter_modalities for m in modalities):
                    continue

            sample = Sample(
                id=item["id"],
                question=item["question"],
                choices=item["choices"],
                answer=item["answer"],
                modalities=modalities,
                reasoning_types=[
                    ReasoningType(r) for r in item.get("reasoning_types", ["causal"])
                ],
                difficulty=item.get("difficulty", "medium"),
                image_path=item.get("image_path"),
                audio_path=item.get("audio_path"),
                metadata=item.get("metadata", {}),
            )
            self.samples.append(sample)

        if self.max_samples:
            self.samples = self.samples[: self.max_samples]

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Sample:
        return self.samples[idx]

    def __iter__(self):
        return iter(self.samples)

    def get_by_modality(self, modality: Modality) -> List[Sample]:
        return [s for s in self.samples if modality in s.modalities]

    def get_by_reasoning_type(self, rtype: ReasoningType) -> List[Sample]:
        return [s for s in self.samples if rtype in s.reasoning_types]

    def get_cross_modal_samples(self) -> List[Sample]:
        return [s for s in self.samples if s.is_cross_modal]

    def statistics(self) -> Dict[str, Any]:
        stats = {
            "total": len(self.samples),
            "by_modality": {},
            "by_reasoning_type": {},
            "by_difficulty": {},
            "cross_modal_count": len(self.get_cross_modal_samples()),
        }
        for m in Modality:
            count = len(self.get_by_modality(m))
            if count > 0:
                stats["by_modality"][m.value] = count
        for r in ReasoningType:
            count = len(self.get_by_reasoning_type(r))
            if count > 0:
                stats["by_reasoning_type"][r.value] = count
        for d in ["easy", "medium", "hard"]:
            stats["by_difficulty"][d] = len(
                [s for s in self.samples if s.difficulty == d]
            )
        return stats
