"""Reference-based preference satisfaction metrics."""

from collections.abc import Sequence
from dataclasses import dataclass

from visual_asset_intelligence.evaluation.ground_truth import (
    GroundTruthDataset,
)
from visual_asset_intelligence.recommendation.attribute_normalization import (
    normalize_attribute_score,
)
from visual_asset_intelligence.schemas.preferences import PreferenceProfile


@dataclass(frozen=True)
class PreferenceMetrics:
    k: int
    returned_count: int
    mean_preference_match: float | None
    per_attribute_match: dict[str, float]
    asset_scores: dict[str, float]


def calculate_preference_metrics(
    ranked_ids: Sequence[str],
    dataset: GroundTruthDataset,
    profile: PreferenceProfile,
    k: int = 5,
) -> PreferenceMetrics:
    if k <= 0:
        raise ValueError("k must be positive")

    if len(set(ranked_ids)) != len(ranked_ids):
        raise ValueError("Duplicate ranked asset IDs")

    selected = list(ranked_ids[:k])

    if set(selected) - dataset.asset_ids:
        raise ValueError("Unknown reference asset IDs")

    preferences = [item for item in profile.preferences if item.importance > 0]

    total_importance = sum(item.importance for item in preferences)

    if total_importance <= 0:
        raise ValueError("No active preferences")

    attribute_matches = {item.attribute_name: [] for item in preferences}

    asset_scores = {}

    for asset_id in selected:
        record = dataset.records[asset_id]
        weighted_score = 0.0

        for item in preferences:
            name = item.attribute_name

            if name not in record.attributes:
                raise ValueError(f"Missing reference attribute: {name}")

            normalized = normalize_attribute_score(
                name,
                record.attributes[name],
            )

            similarity = 1.0 - abs(normalized - item.target)

            attribute_matches[name].append(similarity)

            weighted_score += item.importance * similarity

        asset_scores[asset_id] = weighted_score / total_importance

    return PreferenceMetrics(
        k=k,
        returned_count=len(selected),
        mean_preference_match=(
            sum(asset_scores.values()) / len(selected) if selected else None
        ),
        per_attribute_match={
            name: sum(values) / len(values)
            for name, values in attribute_matches.items()
            if values
        },
        asset_scores=asset_scores,
    )
