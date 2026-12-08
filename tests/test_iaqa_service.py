from unittest.mock import Mock

import pytest
from PIL import Image

pytest.importorskip("torch")
pytest.importorskip("torchvision")
pytest.importorskip("timm")
pytest.importorskip("albumentations")
pytest.importorskip("cv2")

from visual_asset_intelligence.models.iaqa.preprocessing import (
    preprocess_iaqa_image,
)
from visual_asset_intelligence.services.iaqa_service import IAQAService

ATTRIBUTE_NAMES = (
    "BalancingElements",
    "ColorHarmony",
    "Content",
    "DoF",
    "Light",
    "MotionBlur",
    "Object",
    "Repetition",
    "RuleOfThirds",
    "Symmetry",
    "VividColor",
)


def test_iaqa_rgb_preprocessing():
    image = Image.new("RGB", (640, 480))

    tensor = preprocess_iaqa_image(image)

    assert tuple(tensor.shape) == (3, 336, 336)


def test_iaqa_grayscale_preprocessing():
    image = Image.new("L", (640, 480))

    tensor = preprocess_iaqa_image(image)

    assert tuple(tensor.shape) == (3, 336, 336)


def test_combined_iaqa_prediction(tmp_path):
    image_path = tmp_path / "sample.jpg"

    Image.new("RGB", (320, 240)).save(image_path)

    scene_classifier = Mock()
    scene_classifier.predict.return_value = {
        "label": "landscape",
        "class_index": 5,
        "confidence": 0.9,
    }

    predictor = Mock()
    predictor.predict.return_value = {
        "model_name": "scene-aware-vit",
        "model_version": "test-v1",
        "overall_score": 0.75,
        "attributes": {name: 0.5 for name in ATTRIBUTE_NAMES},
    }

    service = IAQAService(
        scene_classifier=scene_classifier,
        predictor=predictor,
    )

    result = service.predict_image(image_path)

    assert result.overall_score == pytest.approx(0.75)
    assert result.scene.label == "landscape"
    assert result.scene.class_index == 5
    assert result.scene.confidence == pytest.approx(0.9)
    assert len(result.attributes) == 11
    assert len(result.asset_id) == 64
    assert result.inference_time_ms >= 0

    scene_classifier.predict.assert_called_once()
    predictor.predict.assert_called_once()

    assert predictor.predict.call_args.kwargs["scene_index"] == 5
