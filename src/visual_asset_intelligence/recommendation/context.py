"""Scene context compatibility for visual recommendations."""

from typing import get_args

from visual_asset_intelligence.recommendation.normalization import (
    validate_finite,
)
from visual_asset_intelligence.schemas.recommendation import (
    ContextMatchingMode,
    SceneLabel,
)

VALID_SCENES = frozenset(get_args(SceneLabel))

VALID_MATCHING_MODES = frozenset(get_args(ContextMatchingMode))


def validate_scene_label(
    scene: str | None,
) -> None:
    """Validate an optional scene label."""
    if scene is not None and scene not in VALID_SCENES:
        raise ValueError(f"Unknown scene label: {scene}")


def validate_scene_confidence(
    confidence: float | None,
) -> float | None:
    """Validate an optional scene confidence score."""
    if confidence is None:
        return None

    confidence = validate_finite(
        confidence,
        "Scene confidence",
    )

    if not 0.0 <= confidence <= 1.0:
        raise ValueError("Scene confidence must be between 0 and 1.")

    return confidence


def calculate_context_compatibility(
    target_scene: SceneLabel | None,
    predicted_scene: SceneLabel | None,
    scene_confidence: float | None = None,
    mode: ContextMatchingMode = "exact",
) -> float | None:
    """Calculate compatibility between target and predicted scenes.

    Returns None when context is inactive or required
    prediction information is unavailable.

    Exact matching returns 1 for matching scenes and 0
    otherwise.

    Confidence-weighted matching returns the classifier
    confidence for matching scenes and 0 otherwise.
    """
    validate_scene_label(target_scene)
    validate_scene_label(predicted_scene)

    confidence = validate_scene_confidence(scene_confidence)

    if mode not in VALID_MATCHING_MODES:
        raise ValueError(f"Unsupported context matching mode: {mode}")

    if target_scene is None:
        return None

    if predicted_scene is None:
        return None

    if target_scene != predicted_scene:
        return 0.0

    if mode == "exact":
        return 1.0

    return confidence
