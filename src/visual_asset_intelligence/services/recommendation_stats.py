"""Aggregate recommendation resource statistics."""

from visual_asset_intelligence.database.repositories import (
    recommendation_stats_repository,
)
from visual_asset_intelligence.database.session import (
    create_session,
)
from visual_asset_intelligence.database.vector_store_manager import (
    VectorStoreManager,
)
from visual_asset_intelligence.schemas.recommendation_system import (
    AestheticModelAvailability,
    RecommendationStatsResponse,
)
from visual_asset_intelligence.services.clip_runtime import (
    is_clip_loaded,
)


def calculate_coverage(
    predicted_assets: int,
    total_assets: int,
) -> float:
    """Calculate percentage of assets with stored predictions."""

    if predicted_assets < 0 or total_assets < 0:
        raise ValueError("Asset counts cannot be negative.")

    if predicted_assets > total_assets:
        raise ValueError("Predicted asset count exceeds total asset count.")

    if total_assets == 0:
        return 0.0

    return 100.0 * predicted_assets / total_assets


def get_recommendation_statistics(
    manager: VectorStoreManager,
    session_factory=create_session,
) -> RecommendationStatsResponse:
    """Collect vector, database, and model runtime statistics."""

    with manager.lock:
        dinov2_vectors = manager.dinov2_store.count()
        clip_vectors = manager.clip_store.count()

    with session_factory() as session:
        repository = recommendation_stats_repository.RecommendationStatsRepository(
            session
        )

        database_stats = repository.get_statistics()

    total_assets = database_stats.total_assets

    available_models = [
        AestheticModelAvailability(
            model_name=model.model_name,
            model_version=model.model_version,
            predicted_assets=model.predicted_assets,
            prediction_count=model.prediction_count,
            coverage_percent=calculate_coverage(
                model.predicted_assets,
                total_assets,
            ),
        )
        for model in database_stats.models
    ]

    return RecommendationStatsResponse(
        total_assets=total_assets,
        dinov2_vectors=dinov2_vectors,
        clip_vectors=clip_vectors,
        aesthetic_predictions=(database_stats.aesthetic_predictions),
        predicted_assets=database_stats.predicted_assets,
        attribute_predictions=(database_stats.attribute_predictions),
        aesthetic_coverage_percent=calculate_coverage(
            database_stats.predicted_assets,
            total_assets,
        ),
        clip_loaded=is_clip_loaded(),
        available_aesthetic_models=available_models,
    )
