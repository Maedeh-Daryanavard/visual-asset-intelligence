"""Generation configuration independent of optional database settings."""

import os
from collections.abc import Mapping

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    FiniteFloat,
    ValidationError,
    model_validator,
)

from visual_asset_intelligence.generation.errors import GenerationConfigError
from visual_asset_intelligence.schemas.generation import (
    MAX_OUTPUT_TOKENS,
    ModelName,
    ProviderName,
)


class ModelConfig(BaseModel):
    """Select an adapter and model independently for each generation task."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    provider: ProviderName = "disabled"
    model: ModelName | None = None
    max_output_tokens: int = Field(default=256, ge=1, le=MAX_OUTPUT_TOKENS)
    timeout_seconds: FiniteFloat = Field(default=120.0, gt=0, le=600)

    @model_validator(mode="after")
    def validate_model(self):
        if self.provider != "disabled" and self.model is None:
            raise ValueError("An enabled provider requires a model name.")
        if self.provider == "disabled" and self.model is not None:
            raise ValueError("A disabled provider must not specify a model.")
        return self


class GenerationSettings(BaseModel):
    """Local-first settings without importing SQLAlchemy, torch or model SDKs."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    text: ModelConfig = Field(default_factory=ModelConfig)
    vision: ModelConfig = Field(default_factory=ModelConfig)
    allow_cloud: bool = False

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None):
        """Read only documented process environment variables.

        Do not load database configuration, API keys, or the database .env file.
        """
        values = os.environ if environ is None else environ

        def model_config(prefix, mock_model):
            provider = values.get(f"{prefix}_PROVIDER", "disabled")
            model = values.get(f"{prefix}_MODEL")
            if provider == "mock" and model is None:
                model = mock_model
            return ModelConfig(
                provider=provider,
                model=model,
                max_output_tokens=values.get(f"{prefix}_MAX_OUTPUT_TOKENS", 256),
                timeout_seconds=values.get(f"{prefix}_TIMEOUT_SECONDS", 120.0),
            )

        try:
            return cls(
                text=model_config("VAI_LLM", "mock-text-v1"),
                vision=model_config("VAI_VLM", "mock-vision-v1"),
                allow_cloud=values.get("VAI_GENERATION_ALLOW_CLOUD", False),
            )
        except ValidationError as exc:
            raise GenerationConfigError(
                "Invalid generation configuration. Check VAI_LLM_*, VAI_VLM_* "
                "and VAI_GENERATION_ALLOW_CLOUD."
            ) from exc
