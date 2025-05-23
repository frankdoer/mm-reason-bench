from .api_model import GeminiModel, OpenAIModel
from .base import BaseModel
from .local_model import HFVisionLanguageModel


def build_model(config: dict) -> BaseModel:
    model_type = config.get("type", "api")
    provider = config.get("provider", "openai")

    if model_type == "api":
        if provider == "openai":
            return OpenAIModel(config)
        elif provider == "google":
            return GeminiModel(config)
        else:
            raise ValueError(f"Unknown API provider: {provider}")
    elif model_type == "local":
        return HFVisionLanguageModel(config)
    else:
        raise ValueError(f"Unknown model type: {model_type}")
