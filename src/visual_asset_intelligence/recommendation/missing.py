"""Missing prediction policies for recommendation ranking."""

import math
from dataclasses import dataclass

from visual_asset_intelligence.schemas.recommendation import (
    MissingPredictionPolicy,
    RecommendationWeights,
)

InternalMissingPolicy = MissingPredictionPolicy


@dataclass(frozen=True)
class MissingPredictionDecision:
    """Describe how missing ranking information was handled."""

    effective_weights: RecommendationWeights | None
    missing_components: tuple[str, ...]
    excluded: bool
    reason: str | None = None


def resolve_missing_predictions(
    weights: RecommendationWeights,
    *,
    aesthetic_available: bool,
    context_available: bool,
    context_active: bool,
    policy: InternalMissingPolicy = "redistribute",
) -> MissingPredictionDecision:
    """Resolve missing information for active ranking criteria."""

    if policy not in (
        "retrieval_only",
        "redistribute",
        "exclude",
    ):
        raise ValueError(f"Unsupported missing prediction policy: {policy}")

    retrieval_weight = weights.retrieval
    aesthetic_weight = weights.aesthetic
    context_weight = weights.context if context_active else 0.0

    initial_total = math.fsum(
        [
            retrieval_weight,
            aesthetic_weight,
            context_weight,
        ]
    )

    if initial_total <= 0:
        raise ValueError("At least one active criterion must have a positive weight.")

    missing = []

    if aesthetic_weight > 0 and not aesthetic_available:
        missing.append("aesthetic")

    if context_weight > 0 and not context_available:
        missing.append("context")

    if missing and policy == "exclude":
        return MissingPredictionDecision(
            effective_weights=None,
            missing_components=tuple(missing),
            excluded=True,
            reason="missing_required_prediction",
        )

    if missing and policy == "retrieval_only":
        if retrieval_weight <= 0:
            return MissingPredictionDecision(
                effective_weights=None,
                missing_components=tuple(missing),
                excluded=True,
                reason="retrieval_fallback_disabled",
            )

        return MissingPredictionDecision(
            effective_weights=RecommendationWeights(
                retrieval=1.0,
                aesthetic=0.0,
                context=0.0,
            ),
            missing_components=tuple(missing),
            excluded=False,
            reason="retrieval_only_fallback",
        )

    if "aesthetic" in missing:
        aesthetic_weight = 0.0

    if "context" in missing:
        context_weight = 0.0

    total = math.fsum(
        [
            retrieval_weight,
            aesthetic_weight,
            context_weight,
        ]
    )

    if total <= 0:
        return MissingPredictionDecision(
            effective_weights=None,
            missing_components=tuple(missing),
            excluded=True,
            reason="no_available_weighted_criteria",
        )

    effective_weights = RecommendationWeights(
        retrieval=retrieval_weight / total,
        aesthetic=aesthetic_weight / total,
        context=context_weight / total,
    )

    return MissingPredictionDecision(
        effective_weights=effective_weights,
        missing_components=tuple(missing),
        excluded=False,
        reason=("weights_redistributed" if missing else None),
    )
