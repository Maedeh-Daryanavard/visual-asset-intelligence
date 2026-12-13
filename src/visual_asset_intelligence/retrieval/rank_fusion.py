"""Weighted reciprocal rank fusion for retrieval results."""

import math

from visual_asset_intelligence.schemas.hybrid_search import (
    HybridSearchResult,
)
from visual_asset_intelligence.schemas.retrieval import (
    SearchResult,
)


def normalize_weights(
    visual_weight: float,
    semantic_weight: float,
) -> tuple[float, float]:
    """Normalize non-negative weights to sum to one."""

    if not all(math.isfinite(weight) for weight in (visual_weight, semantic_weight)):
        raise ValueError("Weights must be finite.")

    if visual_weight < 0 or semantic_weight < 0:
        raise ValueError("Weights must be non-negative.")

    total = visual_weight + semantic_weight

    if total <= 0:
        raise ValueError("At least one weight must be positive.")

    return (
        visual_weight / total,
        semantic_weight / total,
    )


def weighted_reciprocal_rank_fusion(
    visual_results: list[SearchResult],
    semantic_results: list[SearchResult],
    visual_weight: float = 0.5,
    semantic_weight: float = 0.5,
    rrf_k: int = 60,
) -> list[HybridSearchResult]:
    """Fuse independent visual and semantic rankings."""

    if rrf_k < 1:
        raise ValueError("rrf_k must be positive.")

    visual_weight, semantic_weight = normalize_weights(
        visual_weight,
        semantic_weight,
    )

    candidates: dict[str, HybridSearchResult] = {}

    if visual_weight > 0:
        seen_visual: set[str] = set()

        for rank, result in enumerate(
            visual_results,
            start=1,
        ):
            if result.asset_id in seen_visual:
                continue

            seen_visual.add(result.asset_id)

            contribution = visual_weight / (rrf_k + rank)

            candidates[result.asset_id] = HybridSearchResult(
                asset_id=result.asset_id,
                filename=result.filename,
                visual_rank=rank,
                visual_score=result.score,
                visual_contribution=contribution,
                fusion_score=contribution,
            )

    if semantic_weight > 0:
        seen_semantic: set[str] = set()

        for rank, result in enumerate(
            semantic_results,
            start=1,
        ):
            if result.asset_id in seen_semantic:
                continue

            seen_semantic.add(result.asset_id)

            contribution = semantic_weight / (rrf_k + rank)

            candidate = candidates.get(result.asset_id)

            if candidate is None:
                candidate = HybridSearchResult(
                    asset_id=result.asset_id,
                    filename=result.filename,
                    fusion_score=0.0,
                )

                candidates[result.asset_id] = candidate

            candidate.semantic_rank = rank
            candidate.semantic_score = result.score
            candidate.semantic_contribution = contribution

            candidate.fusion_score = (
                candidate.visual_contribution + candidate.semantic_contribution
            )

    return sorted(
        candidates.values(),
        key=lambda item: (
            -item.fusion_score,
            item.asset_id,
        ),
    )
