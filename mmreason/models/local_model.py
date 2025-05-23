"""Local model wrappers using HuggingFace transformers."""

import os
from typing import Any, Dict, List, Optional

import numpy as np
import torch
from PIL import Image

from .base import BaseModel


class HFVisionLanguageModel(BaseModel):
    """Wrapper for HuggingFace vision-language models.

    Supports models with AutoModelForCausalLM + processor pattern
    (LLaVA, Qwen-VL, InternVL, etc.)
    """

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.device = config.get("device", "cuda" if torch.cuda.is_available() else "cpu")
        self.max_new_tokens = config.get("max_tokens", 512)
        self.dtype = getattr(torch, config.get("dtype", "float16"))

        self._load_model(config)

    def _load_model(self, config: Dict[str, Any]):
        from transformers import AutoModelForCausalLM, AutoProcessor, AutoTokenizer

        model_path = config["name"]
        trust = config.get("trust_remote_code", True)

        self.processor = AutoProcessor.from_pretrained(
            model_path, trust_remote_code=trust
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=self.dtype,
            device_map="auto" if self.device == "cuda" else None,
            trust_remote_code=trust,
        )
        self.model.eval()

        # try to get tokenizer separately for models that need it
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(
                model_path, trust_remote_code=trust
            )
        except Exception:
            self.tokenizer = None

    @torch.no_grad()
    def generate(
        self,
        prompt: str,
        image: Optional[Image.Image] = None,
        audio: Optional[np.ndarray] = None,
    ) -> str:
        inputs_dict = {}
        if image is not None:
            inputs = self.processor(
                text=prompt, images=image, return_tensors="pt"
            )
        else:
            inputs = self.processor(text=prompt, return_tensors="pt")

        inputs = {k: v.to(self.model.device) for k, v in inputs.items()}

        outputs = self.model.generate(
            **inputs,
            max_new_tokens=self.max_new_tokens,
            do_sample=False,
        )

        # decode only new tokens
        input_len = inputs.get("input_ids", inputs.get("inputs_embeds")).shape[1]
        generated = outputs[0][input_len:]
        text = self.processor.decode(generated, skip_special_tokens=True)
        return text.strip()

    def generate_batch(
        self,
        prompts: List[str],
        images: Optional[List[Image.Image]] = None,
        audios: Optional[List[np.ndarray]] = None,
    ) -> List[str]:
        # TODO: implement proper batched inference
        results = []
        for i, prompt in enumerate(prompts):
            img = images[i] if images and i < len(images) else None
            aud = audios[i] if audios and i < len(audios) else None
            results.append(self.generate(prompt, img, aud))
        return results
