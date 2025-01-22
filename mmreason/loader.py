"""Data loading utilities with batching and modality handling."""

import io
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image

from .dataset import MMReasonDataset, Modality, Sample


def load_image(path: str, size: Optional[Tuple[int, int]] = None) -> Image.Image:
    img = Image.open(path).convert("RGB")
    if size:
        img = img.resize(size, Image.LANCZOS)
    return img


def load_audio(path: str, sr: int = 16000) -> np.ndarray:
    try:
        import soundfile as sf
        audio, orig_sr = sf.read(path)
        if orig_sr != sr:
            import librosa
            audio = librosa.resample(audio, orig_sr=orig_sr, target_sr=sr)
        return audio
    except ImportError:
        raise ImportError("soundfile and librosa are required for audio loading")


class DataLoader:
    """Batch data loader for evaluation."""

    def __init__(
        self,
        dataset: MMReasonDataset,
        batch_size: int = 8,
        load_media: bool = True,
        image_size: Optional[Tuple[int, int]] = None,
    ):
        self.dataset = dataset
        self.batch_size = batch_size
        self.load_media = load_media
        self.image_size = image_size

    def __len__(self) -> int:
        return (len(self.dataset) + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        batch = []
        for sample in self.dataset:
            item = self._prepare_sample(sample)
            batch.append(item)
            if len(batch) == self.batch_size:
                yield batch
                batch = []
        if batch:
            yield batch

    def _prepare_sample(self, sample: Sample) -> Dict:
        item = {
            "id": sample.id,
            "question": sample.question,
            "choices": sample.choices,
            "answer": sample.answer,
            "modalities": [m.value for m in sample.modalities],
        }

        if self.load_media and sample.image_path:
            data_dir = self.dataset.data_dir
            img_path = data_dir / "images" / sample.image_path
            if img_path.exists():
                item["image"] = load_image(str(img_path), self.image_size)

        if self.load_media and sample.audio_path:
            data_dir = self.dataset.data_dir
            aud_path = data_dir / "audio" / sample.audio_path
            if aud_path.exists():
                item["audio"] = load_audio(str(aud_path))

        return item
