"""Tests for scene context compatibility."""

import pytest
from pydantic import ValidationError

from visual_asset_intelligence.recommendation.context import (
    VALID_SCENES,
    calculate_context_compatibility,
    validate_scene_confidence,
    validate_scene_label,
)
from visual_asset_intelligence.schemas.recommendation import (
    RecommendationRequest,
)


def test_all_scene_classes_available():
    assert len(VALID_SCENES) == 10


@pytest.mark.parametrize(
    "scene",
    sorted(VALID_SCENES),
)
def test_exact_matching_all_scenes(scene):
    score = calculate_context_compatibility(
        target_scene=scene,
        predicted_scene=scene,
    )

    assert score == 1.0


@pytest.mark.parametrize(
    "scene",
    sorted(VALID_SCENES - {"landscape"}),
)
def test_exact_scene_mismatch(scene):
    score = calculate_context_compatibility(
        target_scene="landscape",
        predicted_scene=scene,
    )

    assert score == 0.0


@pytest.mark.parametrize(
    "confidence",
    [0.0, 0.25, 0.5, 0.85, 1.0],
)
def test_confidence_weighted_matching(confidence):
    score = calculate_context_compatibility(
        target_scene="landscape",
        predicted_scene="landscape",
        scene_confidence=confidence,
        mode="confidence_weighted",
    )

    assert score == confidence


def test_confidence_weighted_mismatch():
    score = calculate_context_compatibility(
        target_scene="landscape",
        predicted_scene="cityscape",
        scene_confidence=0.95,
        mode="confidence_weighted",
    )

    assert score == 0.0


def test_exact_matching_ignores_confidence():
    score = calculate_context_compatibility(
        target_scene="landscape",
        predicted_scene="landscape",
        scene_confidence=0.2,
        mode="exact",
    )

    assert score == 1.0


def test_no_target_scene():
    score = calculate_context_compatibility(
        target_scene=None,
        predicted_scene="landscape",
    )

    assert score is None


def test_missing_predicted_scene():
    score = calculate_context_compatibility(
        target_scene="landscape",
        predicted_scene=None,
    )

    assert score is None


def test_both_scenes_missing():
    score = calculate_context_compatibility(
        target_scene=None,
        predicted_scene=None,
    )

    assert score is None


def test_exact_matching_without_confidence():
    score = calculate_context_compatibility(
        target_scene="landscape",
        predicted_scene="landscape",
        scene_confidence=None,
    )

    assert score == 1.0


def test_weighted_matching_without_confidence():
    score = calculate_context_compatibility(
        target_scene="landscape",
        predicted_scene="landscape",
        scene_confidence=None,
        mode="confidence_weighted",
    )

    assert score is None


def test_weighted_mismatch_without_confidence():
    score = calculate_context_compatibility(
        target_scene="landscape",
        predicted_scene="animal",
        scene_confidence=None,
        mode="confidence_weighted",
    )

    assert score == 0.0


@pytest.mark.parametrize(
    "confidence",
    [
        -0.1,
        1.1,
        float("nan"),
        float("inf"),
        float("-inf"),
    ],
)
def test_invalid_confidence(confidence):
    with pytest.raises(ValueError):
        validate_scene_confidence(confidence)


def test_missing_confidence_is_valid():
    assert validate_scene_confidence(None) is None


def test_invalid_target_scene():
    with pytest.raises(ValueError):
        calculate_context_compatibility(
            target_scene="unknown",
            predicted_scene="landscape",
        )


def test_invalid_predicted_scene():
    with pytest.raises(ValueError):
        calculate_context_compatibility(
            target_scene="landscape",
            predicted_scene="unknown",
        )


def test_invalid_matching_mode():
    with pytest.raises(ValueError):
        calculate_context_compatibility(
            target_scene="landscape",
            predicted_scene="landscape",
            mode="unsupported",
        )


def test_missing_scene_label_is_valid():
    assert validate_scene_label(None) is None


def make_request(**overrides):
    """Create a valid recommendation request."""
    payload = {
        "retrieval": {
            "query": "Beautiful landscape",
            "top_k": 20,
            "candidate_k": 20,
        },
        "top_k": 5,
        "target_scene": "landscape",
        "aesthetic_model_version": "test-version",
    }

    payload.update(overrides)

    return RecommendationRequest(**payload)


def test_default_context_matching_mode():
    request = make_request()

    assert request.context_matching_mode == "exact"


def test_confidence_weighted_request():
    request = make_request(
        context_matching_mode="confidence_weighted",
    )

    assert request.context_matching_mode == "confidence_weighted"


def test_invalid_request_matching_mode():
    with pytest.raises(ValidationError):
        make_request(
            context_matching_mode="invalid",
        )


def test_context_mode_serialization():
    request = make_request(
        context_matching_mode="confidence_weighted",
    )

    data = request.model_dump(mode="json")

    assert data["context_matching_mode"] == "confidence_weighted"
