"""Normalize retrieval scores, aesthetic scores, and ranking weights."""

import math

from visual_asset_intelligence.schemas.recommendation import (
    RecommendationWeights,
)

SCORE_TOLERANCE = 1e-8


def validate_finite(value: float, name: str) -> float:
    """Reject non-finite numeric values."""
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite.")

    return float(value)


def clip_unit_interval(value: float) -> float:
    """Clip a finite value to the interval [0, 1]."""
    value = validate_finite(value, "Score")

    return min(1.0, max(0.0, value))


def theoretical_max_rrf_score(rrf_k: int) -> float:
    """Return the maximum possible normalized-weight RRF score."""
    if isinstance(rrf_k, bool) or not isinstance(rrf_k, int) or rrf_k <= 0:
        raise ValueError("rrf_k must be a positive integer.")

    return 1.0 / (rrf_k + 1)


def normalize_rrf_score(
    fusion_score: float,
    rrf_k: int,
) -> float:
    """Normalize weighted RRF using its theoretical upper bound.

    Assumes that the active retrieval modality weights sum to one.
    """
    fusion_score = validate_finite(
        fusion_score,
        "Fusion score",
    )

    maximum = theoretical_max_rrf_score(rrf_k)

    normalized = fusion_score / maximum

    if normalized < -SCORE_TOLERANCE:
        raise ValueError("Fusion score cannot be negative.")

    if normalized > 1.0 + SCORE_TOLERANCE:
        raise ValueError("Fusion score exceeds the theoretical RRF maximum.")

    return clip_unit_interval(normalized)


def normalize_aesthetic_score(
    overall_score: float,
) -> float:
    """Normalize a calibrated aesthetic score for recommendation.

    The original model prediction remains unchanged in storage.
    """
    return clip_unit_interval(overall_score)


def normalize_recommendation_weights(
    weights: RecommendationWeights,
    *,
    retrieval_active: bool = True,
    aesthetic_active: bool = True,
    context_active: bool = True,
    preference_active: bool = False,
) -> RecommendationWeights:
    """Normalize weights over active recommendation criteria."""

    active_weights = {
        "retrieval": (weights.retrieval if retrieval_active else 0.0),
        "aesthetic": (weights.aesthetic if aesthetic_active else 0.0),
        "context": (weights.context if context_active else 0.0),
        "preference": (weights.preference if preference_active else 0.0),
    }

    total = math.fsum(active_weights.values())

    if total <= 0:
        raise ValueError("At least one active criterion must have a positive weight.")

    return RecommendationWeights(
        retrieval=active_weights["retrieval"] / total,
        aesthetic=active_weights["aesthetic"] / total,
        context=active_weights["context"] / total,
        preference=active_weights["preference"] / total,
    )
