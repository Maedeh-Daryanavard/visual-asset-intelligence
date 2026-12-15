"""Aesthetic-aware and context-aware recommendation ranking."""

import math
from dataclasses import dataclass

from visual_asset_intelligence.recommendation.context import (
    calculate_context_compatibility,
)
from visual_asset_intelligence.recommendation.normalization import (
    normalize_aesthetic_score,
    normalize_recommendation_weights,
    normalize_rrf_score,
    validate_finite,
)
from visual_asset_intelligence.schemas.recommendation import (
    ContextMatchingMode,
    RecommendationWeights,
    SceneLabel,
)


@dataclass(frozen=True)
class RankingCandidate:
    """Input candidate for recommendation reranking."""

    asset_id: str
    filename: str
    retrieval_rank: int
    fusion_score: float
    overall_score: float | None = None
    scene_label: SceneLabel | None = None
    scene_confidence: float | None = None


@dataclass(frozen=True)
class RankedCandidate:
    """Candidate with normalized scores and ranking contributions."""

    candidate: RankingCandidate

    retrieval_score: float
    aesthetic_score: float | None
    context_score: float | None

    effective_weights: RecommendationWeights

    retrieval_contribution: float
    aesthetic_contribution: float
    context_contribution: float

    final_score: float


def validate_unit_score(
    value: float,
    name: str,
) -> float:
    """Validate a normalized score."""
    value = validate_finite(value, name)

    if not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be between 0 and 1.")

    return value


def calculate_weighted_score(
    retrieval_score: float,
    aesthetic_score: float | None,
    context_score: float | None,
    weights: RecommendationWeights,
) -> tuple[float, float, float, float]:
    """Calculate individual contributions and the final score.

    Missing scores are permitted only when their effective
    criterion weights are zero.
    """
    retrieval_score = validate_unit_score(
        retrieval_score,
        "Retrieval score",
    )

    if aesthetic_score is not None:
        aesthetic_score = validate_unit_score(
            aesthetic_score,
            "Aesthetic score",
        )

    if context_score is not None:
        context_score = validate_unit_score(
            context_score,
            "Context score",
        )

    total_weight = math.fsum(
        [
            weights.retrieval,
            weights.aesthetic,
            weights.context,
        ]
    )

    if not math.isclose(
        total_weight,
        1.0,
        rel_tol=0.0,
        abs_tol=1e-8,
    ):
        raise ValueError("Effective weights must sum to one.")

    if aesthetic_score is None and weights.aesthetic > 0:
        raise ValueError("Missing aesthetic score has a positive weight.")

    if context_score is None and weights.context > 0:
        raise ValueError("Missing context score has a positive weight.")

    retrieval_contribution = weights.retrieval * retrieval_score

    aesthetic_contribution = weights.aesthetic * (
        aesthetic_score if aesthetic_score is not None else 0.0
    )

    context_contribution = weights.context * (
        context_score if context_score is not None else 0.0
    )

    final_score = math.fsum(
        [
            retrieval_contribution,
            aesthetic_contribution,
            context_contribution,
        ]
    )

    # Protect against negligible floating-point rounding errors.
    final_score = min(1.0, max(0.0, final_score))

    return (
        retrieval_contribution,
        aesthetic_contribution,
        context_contribution,
        final_score,
    )


def score_candidate(
    candidate: RankingCandidate,
    *,
    weights: RecommendationWeights,
    rrf_k: int = 60,
    target_scene: SceneLabel | None = None,
    context_matching_mode: ContextMatchingMode = "exact",
) -> RankedCandidate:
    """Calculate recommendation scores for one candidate.

    Missing active prediction information is rejected here.
    Missing prediction policies are handled separately.
    """
    if candidate.retrieval_rank < 1:
        raise ValueError("Retrieval rank must be positive.")

    retrieval_score = normalize_rrf_score(
        candidate.fusion_score,
        rrf_k,
    )

    aesthetic_score = None

    if candidate.overall_score is not None:
        aesthetic_score = normalize_aesthetic_score(candidate.overall_score)

    context_score = calculate_context_compatibility(
        target_scene=target_scene,
        predicted_scene=candidate.scene_label,
        scene_confidence=candidate.scene_confidence,
        mode=context_matching_mode,
    )

    effective_weights = normalize_recommendation_weights(
        weights,
        context_active=target_scene is not None,
    )

    (
        retrieval_contribution,
        aesthetic_contribution,
        context_contribution,
        final_score,
    ) = calculate_weighted_score(
        retrieval_score=retrieval_score,
        aesthetic_score=aesthetic_score,
        context_score=context_score,
        weights=effective_weights,
    )

    return RankedCandidate(
        candidate=candidate,
        retrieval_score=retrieval_score,
        aesthetic_score=aesthetic_score,
        context_score=context_score,
        effective_weights=effective_weights,
        retrieval_contribution=retrieval_contribution,
        aesthetic_contribution=aesthetic_contribution,
        context_contribution=context_contribution,
        final_score=final_score,
    )


def rerank_candidates(
    candidates: list[RankingCandidate],
    *,
    weights: RecommendationWeights,
    top_k: int = 5,
    rrf_k: int = 60,
    target_scene: SceneLabel | None = None,
    context_matching_mode: ContextMatchingMode = "exact",
) -> list[RankedCandidate]:
    """Rerank candidates by weighted recommendation score."""
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
        raise ValueError("top_k must be a positive integer.")

    asset_ids = [candidate.asset_id for candidate in candidates]

    if len(asset_ids) != len(set(asset_ids)):
        raise ValueError("Duplicate candidate asset IDs are not allowed.")

    ranked = [
        score_candidate(
            candidate,
            weights=weights,
            rrf_k=rrf_k,
            target_scene=target_scene,
            context_matching_mode=context_matching_mode,
        )
        for candidate in candidates
    ]

    ranked.sort(
        key=lambda item: (
            -item.final_score,
            item.candidate.retrieval_rank,
            item.candidate.asset_id,
        )
    )

    return ranked[:top_k]
