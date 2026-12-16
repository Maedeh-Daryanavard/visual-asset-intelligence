"""Missing prediction policies for personalized ranking."""

from visual_asset_intelligence.recommendation.missing import (
    MissingPredictionDecision,
)
from visual_asset_intelligence.recommendation.normalization import (
    normalize_recommendation_weights,
)
from visual_asset_intelligence.schemas.recommendation import (
    MissingPredictionPolicy,
    RecommendationWeights,
)


def resolve_personalized_missing(
    weights: RecommendationWeights,
    *,
    aesthetic_available: bool,
    context_available: bool,
    preference_available: bool,
    context_active: bool,
    policy: MissingPredictionPolicy,
) -> MissingPredictionDecision:
    """Resolve effective weights for available ranking criteria."""

    if policy not in (
        "retrieval_only",
        "redistribute",
        "exclude",
    ):
        raise ValueError("Unknown missing prediction policy.")

    active = normalize_recommendation_weights(
        weights,
        context_active=context_active,
        preference_active=True,
    )

    missing = tuple(
        name
        for name, weight, available in (
            (
                "aesthetic",
                active.aesthetic,
                aesthetic_available,
            ),
            (
                "context",
                active.context,
                context_available,
            ),
            (
                "preference",
                active.preference,
                preference_available,
            ),
        )
        if weight > 0 and not available
    )

    if not missing:
        return MissingPredictionDecision(
            effective_weights=active,
            missing_components=(),
            excluded=False,
            reason=None,
        )

    if policy == "exclude":
        return MissingPredictionDecision(
            effective_weights=None,
            missing_components=missing,
            excluded=True,
            reason="missing_required_prediction",
        )

    if policy == "retrieval_only":
        if active.retrieval <= 0:
            return MissingPredictionDecision(
                effective_weights=None,
                missing_components=missing,
                excluded=True,
                reason="retrieval_fallback_disabled",
            )

        return MissingPredictionDecision(
            effective_weights=RecommendationWeights(
                retrieval=1.0,
                aesthetic=0.0,
                context=0.0,
                preference=0.0,
            ),
            missing_components=missing,
            excluded=False,
            reason="retrieval_only_fallback",
        )

    try:
        effective = normalize_recommendation_weights(
            active,
            aesthetic_active=aesthetic_available,
            context_active=(context_active and context_available),
            preference_active=preference_available,
        )

    except ValueError:
        return MissingPredictionDecision(
            effective_weights=None,
            missing_components=missing,
            excluded=True,
            reason="no_available_weighted_criteria",
        )

    return MissingPredictionDecision(
        effective_weights=effective,
        missing_components=missing,
        excluded=False,
        reason="weights_redistributed",
    )
