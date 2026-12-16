"""Schemas for recommendation statistics and configuration."""

from typing import Literal

from pydantic import BaseModel, Field

from visual_asset_intelligence.schemas.preferences import AttributeName
from visual_asset_intelligence.schemas.recommendation import (
    ContextMatchingMode,
    MissingPredictionPolicy,
    PreferenceMissingPolicy,
    RecommendationWeights,
    SceneLabel,
)


class AestheticModelAvailability(BaseModel):
    """Stored predictions associated with a model version."""

    model_name: str
    model_version: str

    predicted_assets: int = Field(ge=0)
    prediction_count: int = Field(ge=0)

    coverage_percent: float = Field(
        ge=0.0,
        le=100.0,
    )


class RecommendationStatsResponse(BaseModel):
    """Current recommendation resource statistics."""

    status: Literal["ready"] = "ready"

    total_assets: int = Field(ge=0)

    dinov2_vectors: int = Field(ge=0)
    clip_vectors: int = Field(ge=0)

    aesthetic_predictions: int = Field(ge=0)
    predicted_assets: int = Field(ge=0)
    attribute_predictions: int = Field(ge=0)

    aesthetic_coverage_percent: float = Field(
        ge=0.0,
        le=100.0,
    )

    clip_loaded: bool

    available_aesthetic_models: list[AestheticModelAvailability] = Field(
        default_factory=list
    )


class RecommendationConfigResponse(BaseModel):
    """Supported recommendation capabilities and defaults."""

    supported_query_modes: list[Literal["text", "indexed_image", "hybrid"]]

    supported_scenes: list[SceneLabel]

    supported_context_modes: list[ContextMatchingMode]

    supported_missing_prediction_policies: list[MissingPredictionPolicy]

    default_weights: RecommendationWeights

    default_top_k: int = Field(ge=1)
    max_top_k: int = Field(ge=1)

    default_candidate_k: int = Field(
        ge=1,
        description="Default candidate count per retrieval modality.",
    )

    max_candidate_k: int = Field(ge=1)

    default_retrieval_top_k: int = Field(
        ge=1,
        description="Default fused retrieval pool size.",
    )

    max_retrieval_top_k: int = Field(
        ge=1,
        description="Maximum fused retrieval pool size.",
    )

    recommended_retrieval_top_k: int = Field(
        ge=1,
        description="Suggested fused pool size for recommendation reranking.",
    )

    default_rrf_k: int = Field(ge=1)

    default_context_matching_mode: ContextMatchingMode

    default_missing_prediction_policy: MissingPredictionPolicy

    default_aesthetic_model_name: str

    online_aesthetic_inference: bool = False

    uploaded_image_recommendation: bool = False

    metadata_filtering_supported: bool = True

    ranking_explanations_supported: bool = True

    personalization_supported: bool = True

    inline_preferences_supported: bool = True

    stored_profiles_supported: bool = True

    attribute_explanations_supported: bool = True

    supported_preference_attributes: list[AttributeName]

    supported_preference_missing_policies: list[PreferenceMissingPolicy]

    default_preference_missing_policy: PreferenceMissingPolicy

    default_personalized_weights: RecommendationWeights

    max_preference_attributes: int = Field(ge=1)

    preference_target_range: tuple[float, float] = (0.0, 1.0)

    preference_importance_range: tuple[float, float] = (0.0, 1.0)
