"""Tests for aesthetic prediction schemas."""

import pytest
from pydantic import ValidationError

from visual_asset_intelligence.schemas.aesthetics import (
    AestheticPrediction,
    AttributePrediction,
    ScenePrediction,
)


@pytest.fixture
def sample_prediction():
    """Create synthetic prediction data for testing."""

    return {
        "asset_id": "a" * 64,
        "model_name": "test-model",
        "model_version": "test-v1",
        "overall_score": 0.75,
        "attributes": [
            {
                "name": f"attribute_{index}",
                "score": 0.5,
            }
            for index in range(11)
        ],
        "scene": {
            "label": "test_scene",
            "class_index": 0,
            "confidence": 0.9,
        },
        "inference_time_ms": 100.0,
    }


def test_valid_prediction(sample_prediction):
    prediction = AestheticPrediction.model_validate(sample_prediction)

    assert prediction.overall_score == 0.75
    assert len(prediction.attributes) == 11


def test_invalid_attribute_count(sample_prediction):
    sample_prediction["attributes"].pop()

    with pytest.raises(ValidationError):
        AestheticPrediction.model_validate(sample_prediction)


def test_invalid_scene_confidence():
    with pytest.raises(ValidationError):
        ScenePrediction(
            label="test_scene",
            class_index=0,
            confidence=1.5,
        )


def test_non_finite_attribute_score():
    with pytest.raises(ValidationError):
        AttributePrediction(
            name="test_attribute",
            score=float("nan"),
        )


def test_negative_inference_time(sample_prediction):
    sample_prediction["inference_time_ms"] = -1

    with pytest.raises(ValidationError):
        AestheticPrediction.model_validate(sample_prediction)


def test_prediction_without_asset_id(sample_prediction):
    sample_prediction["asset_id"] = None

    prediction = AestheticPrediction.model_validate(sample_prediction)

    assert prediction.asset_id is None
