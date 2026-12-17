"""Reference-based recommendation quality metrics."""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from visual_asset_intelligence.evaluation.ground_truth import (
    SCENE_LABELS,
    GroundTruthDataset,
)


@dataclass(frozen=True)
class RecommendationQualityMetrics:
    k: int
    returned_count: int
    mean_aesthetic: float | None
    mean_attributes: dict[str, float]
    scene_match: float | None
    scene_coverage: float
    scene_labeled_count: int


def calculate_recommendation_quality(
    ranked_ids: Sequence[str],
    dataset: GroundTruthDataset,
    k: int = 5,
    target_scene: str | None = None,
) -> RecommendationQualityMetrics:
    if k <= 0:
        raise ValueError("k must be positive")

    if len(set(ranked_ids)) != len(ranked_ids):
        raise ValueError("Duplicate ranked asset IDs")

    if target_scene is not None and target_scene not in SCENE_LABELS:
        raise ValueError("Invalid target scene")

    selected = list(ranked_ids[:k])

    unknown = set(selected) - dataset.asset_ids

    if unknown:
        raise ValueError("Unknown reference asset IDs")

    records = [dataset.records[asset_id] for asset_id in selected]

    labeled = [record for record in records if record.scene_label is not None]

    mean_aesthetic = (
        float(np.mean([record.overall_score for record in records]))
        if records
        else None
    )

    mean_attributes = (
        {
            name: float(np.mean([record.attributes[name] for record in records]))
            for name in records[0].attributes
        }
        if records
        else {}
    )

    scene_match = None

    if target_scene is not None and labeled:
        scene_match = sum(
            record.scene_label == target_scene for record in labeled
        ) / len(labeled)

    return RecommendationQualityMetrics(
        k=k,
        returned_count=len(records),
        mean_aesthetic=mean_aesthetic,
        mean_attributes=mean_attributes,
        scene_match=scene_match,
        scene_coverage=(len(labeled) / len(records) if records else 0.0),
        scene_labeled_count=len(labeled),
    )
