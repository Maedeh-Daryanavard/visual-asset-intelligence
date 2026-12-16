"""Personalized candidate ranking and structured explanations."""

from dataclasses import asdict, dataclass

from visual_asset_intelligence.recommendation.context import (
    calculate_context_compatibility,
)
from visual_asset_intelligence.recommendation.normalization import (
    normalize_aesthetic_score,
    normalize_rrf_score,
)
from visual_asset_intelligence.recommendation.personalized_missing import (
    resolve_personalized_missing,
)
from visual_asset_intelligence.recommendation.personalized_scoring import (
    calculate_personalized_score,
)
from visual_asset_intelligence.recommendation.preference_matching import (
    calculate_preference_match,
)
from visual_asset_intelligence.recommendation.reranking import (
    RankingCandidate,
)
from visual_asset_intelligence.schemas.preferences import (
    PreferenceProfile,
)
from visual_asset_intelligence.schemas.recommendation import (
    AttributeMatchExplanation,
    PreferenceMatchExplanation,
    RecommendationComponents,
    RecommendationContributions,
    RecommendationRequest,
    RecommendationWeights,
)


@dataclass(frozen=True)
class PersonalizedRankedCandidate:
    """Ranked candidate with personalized explanations."""

    candidate: RankingCandidate

    components: RecommendationComponents

    effective_weights: RecommendationWeights

    contributions: RecommendationContributions

    final_score: float

    preference_match: PreferenceMatchExplanation

    reasons: tuple[str, ...]


@dataclass(frozen=True)
class PersonalizedRankingResult:
    """Personalized ranking results and exclusion count."""

    results: list[PersonalizedRankedCandidate]

    excluded_count: int

    candidate_count: int


def rerank_personalized(
    candidates: list[RankingCandidate],
    *,
    attribute_scores: dict[str, dict[str, float]],
    profile: PreferenceProfile,
    request: RecommendationRequest,
    rrf_k: int,
) -> PersonalizedRankingResult:
    """Rank all candidates before selecting the final top-k."""

    asset_ids = [candidate.asset_id for candidate in candidates]

    if len(asset_ids) != len(set(asset_ids)):
        raise ValueError("Duplicate candidate asset IDs.")

    results = []
    excluded_count = 0

    for candidate in candidates:
        retrieval = normalize_rrf_score(
            candidate.fusion_score,
            rrf_k,
        )

        aesthetic = (
            normalize_aesthetic_score(candidate.overall_score)
            if candidate.overall_score is not None
            else None
        )

        context = calculate_context_compatibility(
            target_scene=request.target_scene,
            predicted_scene=candidate.scene_label,
            scene_confidence=candidate.scene_confidence,
            mode=request.context_matching_mode,
        )

        match = calculate_preference_match(
            attribute_scores.get(
                candidate.asset_id,
                {},
            ),
            profile,
            policy=request.preference_missing_policy,
        )

        decision = resolve_personalized_missing(
            request.weights,
            aesthetic_available=aesthetic is not None,
            context_available=context is not None,
            preference_available=match.score is not None,
            context_active=request.target_scene is not None,
            policy=request.missing_prediction_policy,
        )

        if decision.excluded:
            excluded_count += 1
            continue

        weights = decision.effective_weights

        if weights is None:
            raise RuntimeError("Included candidate has no effective weights.")

        score = calculate_personalized_score(
            retrieval_score=retrieval,
            aesthetic_score=aesthetic,
            context_score=context,
            preference_score=match.score,
            weights=weights,
        )

        preference_explanation = PreferenceMatchExplanation(
            score=match.score,
            coverage=match.coverage,
            active_attributes=match.active_attributes,
            matched_attributes=match.matched_attributes,
            missing_attributes=list(match.missing_attributes),
            policy=match.policy,
            matches=[
                AttributeMatchExplanation(
                    **asdict(item),
                    ranking_contribution=(item.contribution * weights.preference),
                )
                for item in match.matches
            ],
        )

        contributions = RecommendationContributions(
            retrieval=score.retrieval_contribution,
            aesthetic=score.aesthetic_contribution,
            context=score.context_contribution,
            preference=score.preference_contribution,
        )

        reasons = [
            f"Retrieval contribution: {contributions.retrieval:.4f}.",
            f"Aesthetic contribution: {contributions.aesthetic:.4f}.",
            f"Context contribution: {contributions.context:.4f}.",
            f"Preference contribution: {contributions.preference:.4f}.",
            f"Preference coverage: {match.coverage:.1%}.",
        ]

        if match.score is not None:
            reasons.append(f"Preference similarity: {match.score:.4f}.")

        if decision.missing_components:
            reasons.append(
                "Missing criteria: " + ", ".join(decision.missing_components) + "."
            )

        if decision.reason:
            reasons.append(f"Missing-data decision: {decision.reason}.")

        if match.missing_attributes:
            reasons.append(
                "Missing preferred attributes: "
                + ", ".join(match.missing_attributes)
                + "."
            )

        results.append(
            PersonalizedRankedCandidate(
                candidate=candidate,
                components=RecommendationComponents(
                    retrieval=retrieval,
                    aesthetic=aesthetic,
                    context=context,
                    preference=match.score,
                ),
                effective_weights=weights,
                contributions=contributions,
                final_score=score.final_score,
                preference_match=preference_explanation,
                reasons=tuple(reasons),
            )
        )

    results.sort(
        key=lambda item: (
            -item.final_score,
            item.candidate.retrieval_rank,
            item.candidate.asset_id,
        )
    )

    return PersonalizedRankingResult(
        results=results[: request.top_k],
        excluded_count=excluded_count,
        candidate_count=len(candidates),
    )
