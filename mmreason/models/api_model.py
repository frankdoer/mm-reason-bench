"""API-based model wrappers (OpenAI, Google, etc.)."""

import base64
import io
import os
import time
from typing import Any, Dict, List, Optional

import numpy as np
from PIL import Image

from .base import BaseModel


def _encode_image_base64(image: Image.Image) -> str:
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")


class OpenAIModel(BaseModel):
    """Wrapper for OpenAI vision models (GPT-4V, GPT-4o, etc.)."""

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        api_key = os.environ.get(config.get("api_key_env", "OPENAI_API_KEY"))
        if not api_key:
            raise ValueError("OPENAI_API_KEY not set")

        from openai import OpenAI
        self.client = OpenAI(api_key=api_key)
        self.max_tokens = config.get("max_tokens", 1024)
        self.temperature = config.get("temperature", 0.0)

    def generate(
        self,
        prompt: str,
        image: Optional[Image.Image] = None,
        audio: Optional[np.ndarray] = None,
    ) -> str:
        messages = []
        content = []

        if image is not None and self.supports_image:
            b64 = _encode_image_base64(image)
            content.append({
                "type": "image_url",
                "image_url": {"url": f"data:image/png;base64,{b64}"}
            })

        content.append({"type": "text", "text": prompt})
        messages.append({"role": "user", "content": content})

        try:
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=messages,
                max_tokens=self.max_tokens,
                temperature=self.temperature,
            )
            return response.choices[0].message.content
        except Exception as e:
            # rate limit handling
            if "rate_limit" in str(e).lower():
                time.sleep(5)
                return self.generate(prompt, image, audio)
            raise

    def generate_batch(
        self,
        prompts: List[str],
        images: Optional[List[Image.Image]] = None,
        audios: Optional[List[np.ndarray]] = None,
    ) -> List[str]:
        results = []
        for i, prompt in enumerate(prompts):
            img = images[i] if images and i < len(images) else None
            aud = audios[i] if audios and i < len(audios) else None
            results.append(self.generate(prompt, img, aud))
        return results


class GeminiModel(BaseModel):
    """Wrapper for Google Gemini models."""

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        api_key = os.environ.get(config.get("api_key_env", "GOOGLE_API_KEY"))
        if not api_key:
            raise ValueError("GOOGLE_API_KEY not set")

        import google.generativeai as genai
        genai.configure(api_key=api_key)
        self.model = genai.GenerativeModel(self.model_name)
        self.max_tokens = config.get("max_tokens", 2048)
        self.temperature = config.get("temperature", 0.0)

    def generate(
        self,
        prompt: str,
        image: Optional[Image.Image] = None,
        audio: Optional[np.ndarray] = None,
    ) -> str:
        parts = []
        if image is not None:
            parts.append(image)
        parts.append(prompt)

        generation_config = {
            "max_output_tokens": self.max_tokens,
            "temperature": self.temperature,
        }

        response = self.model.generate_content(
            parts,
            generation_config=generation_config,
        )
        return response.text

    def generate_batch(
        self,
        prompts: List[str],
        images: Optional[List[Image.Image]] = None,
        audios: Optional[List[np.ndarray]] = None,
    ) -> List[str]:
        results = []
        for i, prompt in enumerate(prompts):
            img = images[i] if images and i < len(images) else None
            aud = audios[i] if audios and i < len(audios) else None
            results.append(self.generate(prompt, img, aud))
            time.sleep(0.5)  # basic rate limiting
        return results


def build_model(config: Dict[str, Any]) -> BaseModel:
    """Factory function to create model from config."""
    provider = config.get("provider", "openai")
    if provider == "openai":
        return OpenAIModel(config)
    elif provider == "google":
        return GeminiModel(config)
    else:
        raise ValueError(f"Unknown provider: {provider}")
