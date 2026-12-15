"""Expose supported recommendation configuration."""

from typing import get_args

from visual_asset_intelligence.schemas.hybrid_search import (
    HybridSearchRequest,
)
from visual_asset_intelligence.schemas.recommendation import (
    ContextMatchingMode,
    MissingPredictionPolicy,
    RecommendationRequest,
    RecommendationWeights,
    SceneLabel,
)
from visual_asset_intelligence.schemas.recommendation_system import (
    RecommendationConfigResponse,
)


def get_recommendation_configuration() -> RecommendationConfigResponse:
    """Build configuration from existing request schemas."""

    recommendation_fields = RecommendationRequest.model_fields

    retrieval_fields = HybridSearchRequest.model_fields

    recommendation_schema = RecommendationRequest.model_json_schema()

    retrieval_schema = HybridSearchRequest.model_json_schema()

    return RecommendationConfigResponse(
        supported_query_modes=[
            "text",
            "indexed_image",
            "hybrid",
        ],
        supported_scenes=list(get_args(SceneLabel)),
        supported_context_modes=list(get_args(ContextMatchingMode)),
        supported_missing_prediction_policies=list(get_args(MissingPredictionPolicy)),
        default_weights=RecommendationWeights(),
        default_top_k=(recommendation_fields["top_k"].default),
        max_top_k=(recommendation_schema["properties"]["top_k"]["maximum"]),
        default_candidate_k=(retrieval_fields["candidate_k"].default),
        max_candidate_k=(retrieval_schema["properties"]["candidate_k"]["maximum"]),
        default_retrieval_top_k=(retrieval_fields["top_k"].default),
        max_retrieval_top_k=(retrieval_schema["properties"]["top_k"]["maximum"]),
        recommended_retrieval_top_k=min(
            retrieval_fields["candidate_k"].default,
            retrieval_schema["properties"]["top_k"]["maximum"],
        ),
        default_rrf_k=(retrieval_fields["rrf_k"].default),
        default_context_matching_mode=(
            recommendation_fields["context_matching_mode"].default
        ),
        default_missing_prediction_policy=(
            recommendation_fields["missing_prediction_policy"].default
        ),
        default_aesthetic_model_name=(
            recommendation_fields["aesthetic_model_name"].default
        ),
        online_aesthetic_inference=False,
        uploaded_image_recommendation=False,
        metadata_filtering_supported=True,
        ranking_explanations_supported=True,
    )
