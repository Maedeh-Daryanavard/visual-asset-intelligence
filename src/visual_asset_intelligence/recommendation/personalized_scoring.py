"""Four-component personalized recommendation scoring."""

import math
from dataclasses import dataclass

from visual_asset_intelligence.recommendation.normalization import (
    clip_unit_interval,
)
from visual_asset_intelligence.recommendation.reranking import (
    validate_unit_score,
)
from visual_asset_intelligence.schemas.recommendation import (
    RecommendationWeights,
)


@dataclass(frozen=True)
class PersonalizedScore:
    """Individual contributions to personalized ranking."""

    retrieval_contribution: float

    aesthetic_contribution: float

    context_contribution: float

    preference_contribution: float

    final_score: float


def calculate_personalized_score(
    *,
    retrieval_score: float,
    aesthetic_score: float | None,
    context_score: float | None,
    preference_score: float | None,
    weights: RecommendationWeights,
) -> PersonalizedScore:
    """Calculate a validated four-component recommendation score."""

    scores = {
        "retrieval": retrieval_score,
        "aesthetic": aesthetic_score,
        "context": context_score,
        "preference": preference_score,
    }

    weight_values = {
        "retrieval": weights.retrieval,
        "aesthetic": weights.aesthetic,
        "context": weights.context,
        "preference": weights.preference,
    }

    total_weight = math.fsum(weight_values.values())

    if not math.isclose(
        total_weight,
        1.0,
        rel_tol=0.0,
        abs_tol=1e-8,
    ):
        raise ValueError("Effective weights must sum to one.")

    contributions = {}

    for name, score in scores.items():
        weight = weight_values[name]

        if score is None:
            if weight > 0:
                raise ValueError(f"Missing {name} score has a positive weight.")

            contributions[name] = 0.0

        else:
            normalized = validate_unit_score(
                score,
                f"{name} score",
            )

            contributions[name] = weight * normalized

    final_score = clip_unit_interval(math.fsum(contributions.values()))

    return PersonalizedScore(
        retrieval_contribution=contributions["retrieval"],
        aesthetic_contribution=contributions["aesthetic"],
        context_contribution=contributions["context"],
        preference_contribution=contributions["preference"],
        final_score=final_score,
    )
