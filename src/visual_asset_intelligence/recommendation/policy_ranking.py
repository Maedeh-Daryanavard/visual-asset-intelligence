"""Policy-aware recommendation reranking."""

from dataclasses import dataclass

from visual_asset_intelligence.recommendation.context import (
    calculate_context_compatibility,
)
from visual_asset_intelligence.recommendation.missing import (
    InternalMissingPolicy,
    MissingPredictionDecision,
    resolve_missing_predictions,
)
from visual_asset_intelligence.recommendation.reranking import (
    RankedCandidate,
    RankingCandidate,
    score_candidate,
)
from visual_asset_intelligence.schemas.recommendation import (
    ContextMatchingMode,
    RecommendationWeights,
    SceneLabel,
)


@dataclass(frozen=True)
class CandidateRankingOutcome:
    """Ranking result and missing prediction decision."""

    candidate: RankingCandidate
    decision: MissingPredictionDecision
    ranked: RankedCandidate | None


@dataclass(frozen=True)
class PolicyRankingResult:
    """Recommendation results with candidate-level decisions."""

    results: list[CandidateRankingOutcome]
    excluded: list[CandidateRankingOutcome]
    candidate_count: int
    missing_prediction_count: int
    redistributed_count: int


def score_candidate_with_policy(
    candidate: RankingCandidate,
    *,
    weights: RecommendationWeights,
    rrf_k: int = 60,
    target_scene: SceneLabel | None = None,
    context_matching_mode: ContextMatchingMode = "exact",
    policy: InternalMissingPolicy = "redistribute",
) -> CandidateRankingOutcome:
    """Score one candidate with explicit missing-data handling."""

    context_score = calculate_context_compatibility(
        target_scene=target_scene,
        predicted_scene=candidate.scene_label,
        scene_confidence=candidate.scene_confidence,
        mode=context_matching_mode,
    )

    decision = resolve_missing_predictions(
        weights,
        aesthetic_available=(candidate.overall_score is not None),
        context_available=context_score is not None,
        context_active=target_scene is not None,
        policy=policy,
    )

    if decision.excluded:
        return CandidateRankingOutcome(
            candidate=candidate,
            decision=decision,
            ranked=None,
        )

    if decision.effective_weights is None:
        raise RuntimeError("Included candidate has no effective weights.")

    ranked = score_candidate(
        candidate,
        weights=decision.effective_weights,
        rrf_k=rrf_k,
        target_scene=target_scene,
        context_matching_mode=context_matching_mode,
    )

    return CandidateRankingOutcome(
        candidate=candidate,
        decision=decision,
        ranked=ranked,
    )


def rerank_with_policy(
    candidates: list[RankingCandidate],
    *,
    weights: RecommendationWeights,
    top_k: int = 5,
    rrf_k: int = 60,
    target_scene: SceneLabel | None = None,
    context_matching_mode: ContextMatchingMode = "exact",
    policy: InternalMissingPolicy = "redistribute",
) -> PolicyRankingResult:
    """Rerank candidates without requiring complete predictions."""

    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
        raise ValueError("top_k must be a positive integer.")

    if policy not in (
        "retrieval_only",
        "redistribute",
        "exclude",
    ):
        raise ValueError(f"Unsupported missing prediction policy: {policy}")

    asset_ids = [candidate.asset_id for candidate in candidates]

    if len(asset_ids) != len(set(asset_ids)):
        raise ValueError("Duplicate candidate asset IDs are not allowed.")

    included = []
    excluded = []

    missing_count = 0
    redistributed_count = 0

    for candidate in candidates:
        outcome = score_candidate_with_policy(
            candidate,
            weights=weights,
            rrf_k=rrf_k,
            target_scene=target_scene,
            context_matching_mode=context_matching_mode,
            policy=policy,
        )

        if outcome.decision.missing_components:
            missing_count += 1

        if outcome.decision.excluded:
            excluded.append(outcome)
            continue

        if outcome.decision.reason == "weights_redistributed":
            redistributed_count += 1

        included.append(outcome)

    def ranking_key(outcome):
        if outcome.ranked is None:
            raise RuntimeError("Included candidate has no ranking score.")

        return (
            -outcome.ranked.final_score,
            outcome.candidate.retrieval_rank,
            outcome.candidate.asset_id,
        )

    included.sort(key=ranking_key)

    return PolicyRankingResult(
        results=included[:top_k],
        excluded=excluded,
        candidate_count=len(candidates),
        missing_prediction_count=missing_count,
        redistributed_count=redistributed_count,
    )
