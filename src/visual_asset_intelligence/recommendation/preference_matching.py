"""Match aesthetic attribute predictions to explicit preferences."""

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

from visual_asset_intelligence.recommendation.attribute_normalization import (
    normalize_attribute_score,
)
from visual_asset_intelligence.recommendation.normalization import (
    clip_unit_interval,
)
from visual_asset_intelligence.schemas.preferences import (
    PreferenceProfile,
)

PreferenceMissingPolicy = Literal[
    "strict",
    "available_only",
]


@dataclass(frozen=True)
class AttributeMatch:
    """Explain the match for one preferred attribute."""

    attribute_name: str
    raw_score: float | None
    normalized_score: float | None
    target: float
    importance: float
    similarity: float | None
    contribution: float
    available: bool


@dataclass(frozen=True)
class PreferenceMatchResult:
    """Complete preference matching result."""

    score: float | None
    coverage: float
    active_attributes: int
    matched_attributes: int
    missing_attributes: tuple[str, ...]
    matches: tuple[AttributeMatch, ...]
    policy: PreferenceMissingPolicy


def calculate_preference_match(
    scores: Mapping[str, float],
    profile: PreferenceProfile,
    *,
    policy: PreferenceMissingPolicy = "strict",
) -> PreferenceMatchResult:
    """Calculate weighted similarity to explicit user preferences."""

    if policy not in ("strict", "available_only"):
        raise ValueError("Unknown preference missing policy.")

    active = [item for item in profile.preferences if item.importance > 0]

    total_importance = math.fsum(item.importance for item in active)

    if total_importance <= 0:
        raise ValueError("At least one active preference is required.")

    available = [item for item in active if item.attribute_name in scores]

    missing = tuple(
        item.attribute_name for item in active if item.attribute_name not in scores
    )

    available_importance = math.fsum(item.importance for item in available)

    coverage = clip_unit_interval(available_importance / total_importance)

    score_available = available_importance > 0 and (
        policy == "available_only" or not missing
    )

    denominator = (
        available_importance if policy == "available_only" else total_importance
    )

    matches = []

    for item in active:
        name = item.attribute_name

        if name not in scores:
            matches.append(
                AttributeMatch(
                    attribute_name=name,
                    raw_score=None,
                    normalized_score=None,
                    target=item.target,
                    importance=item.importance,
                    similarity=None,
                    contribution=0.0,
                    available=False,
                )
            )
            continue

        raw_score = scores[name]

        normalized = normalize_attribute_score(
            name,
            raw_score,
        )

        similarity = clip_unit_interval(1.0 - abs(normalized - item.target))

        contribution = (
            item.importance * similarity / denominator if score_available else 0.0
        )

        matches.append(
            AttributeMatch(
                attribute_name=name,
                raw_score=raw_score,
                normalized_score=normalized,
                target=item.target,
                importance=item.importance,
                similarity=similarity,
                contribution=contribution,
                available=True,
            )
        )

    score = (
        clip_unit_interval(math.fsum(item.contribution for item in matches))
        if score_available
        else None
    )

    return PreferenceMatchResult(
        score=score,
        coverage=coverage,
        active_attributes=len(active),
        matched_attributes=len(available),
        missing_attributes=missing,
        matches=tuple(matches),
        policy=policy,
    )
