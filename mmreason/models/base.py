"""Base model interface for evaluation."""

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Union

import numpy as np
from PIL import Image


class BaseModel(ABC):
    """Abstract base for all model wrappers."""

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.model_name = config.get("name", "unknown")
        self.supports_image = config.get("supports_image", True)
        self.supports_audio = config.get("supports_audio", False)

    @abstractmethod
    def generate(
        self,
        prompt: str,
        image: Optional[Image.Image] = None,
        audio: Optional[np.ndarray] = None,
    ) -> str:
        """Generate response given a prompt and optional media inputs."""
        pass

    @abstractmethod
    def generate_batch(
        self,
        prompts: List[str],
        images: Optional[List[Image.Image]] = None,
        audios: Optional[List[np.ndarray]] = None,
    ) -> List[str]:
        pass

    def get_supported_modalities(self) -> List[str]:
        mods = ["text"]
        if self.supports_image:
            mods.append("image")
        if self.supports_audio:
            mods.append("audio")
        return mods

    def __repr__(self):
        return f"{self.__class__.__name__}({self.model_name})"
