"""Schemas for aesthetic quality predictions."""

from datetime import datetime, timezone

from pydantic import BaseModel, Field, FiniteFloat


class AttributePrediction(BaseModel):
    """Prediction for an individual aesthetic attribute."""

    name: str = Field(min_length=1)
    score: FiniteFloat


class ScenePrediction(BaseModel):
    """Scene classification result."""

    label: str = Field(min_length=1)
    class_index: int = Field(ge=0)
    confidence: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
    )


class AestheticPrediction(BaseModel):
    """Structured aesthetic quality prediction."""

    asset_id: str | None = Field(
        default=None,
        min_length=64,
        max_length=64,
    )

    model_name: str
    model_version: str

    overall_score: FiniteFloat

    attributes: list[AttributePrediction] = Field(
        min_length=11,
        max_length=11,
    )

    scene: ScenePrediction

    inference_time_ms: float = Field(ge=0)

    predicted_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
