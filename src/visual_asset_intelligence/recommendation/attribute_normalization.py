"""Normalize aesthetic attributes for personalized ranking."""

from collections.abc import Mapping
from typing import Final

from visual_asset_intelligence.recommendation.normalization import (
    clip_unit_interval,
    validate_finite,
)

ATTRIBUTE_RANGES: Final[dict[str, tuple[float, float]]] = {
    "BalancingElements": (-1.0, 1.0),
    "ColorHarmony": (-1.0, 1.0),
    "Content": (-1.0, 1.0),
    "DoF": (-1.0, 1.0),
    "Light": (-1.0, 1.0),
    "MotionBlur": (-1.0, 1.0),
    "Object": (-1.0, 1.0),
    "Repetition": (0.0, 1.0),
    "RuleOfThirds": (-1.0, 1.0),
    "Symmetry": (0.0, 1.0),
    "VividColor": (-1.0, 1.0),
}


def normalize_attribute_score(
    attribute_name: str,
    score: float,
) -> float:
    """Map a finite native attribute score to [0, 1]."""

    if attribute_name not in ATTRIBUTE_RANGES:
        raise ValueError(f"Unknown aesthetic attribute: {attribute_name}")

    score = validate_finite(
        score,
        attribute_name,
    )

    lower, upper = ATTRIBUTE_RANGES[attribute_name]

    normalized = (score - lower) / (upper - lower)

    return clip_unit_interval(normalized)


def normalize_attribute_scores(
    scores: Mapping[str, float],
) -> dict[str, float]:
    """Normalize available attributes without modifying input."""

    return {
        name: normalize_attribute_score(name, score) for name, score in scores.items()
    }
