"""Tests for scene classification components."""

from unittest.mock import patch

import pytest
from PIL import Image

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")

from visual_asset_intelligence.models.scene.classifier import (  # noqa: E402
    SceneClassifier,
)
from visual_asset_intelligence.models.scene.labels import (  # noqa: E402
    NUM_SCENE_CLASSES,
    SCENE_LABELS,
    SCENE_TO_INDEX,
)
from visual_asset_intelligence.models.scene.preprocessing import (  # noqa: E402
    preprocess_scene_image,
)


def test_scene_label_count():
    assert NUM_SCENE_CLASSES == 10


def test_scene_label_mapping():
    assert SCENE_TO_INDEX["animal"] == 0
    assert SCENE_TO_INDEX["human"] == 3
    assert SCENE_TO_INDEX["landscape"] == 5
    assert SCENE_TO_INDEX["static"] == 9


def test_unique_scene_labels():
    assert len(set(SCENE_LABELS)) == 10


def test_scene_preprocessing_shape():
    image = Image.new("RGB", (400, 300))

    tensor = preprocess_scene_image(image)

    assert tensor.shape == (3, 160, 160)


def test_grayscale_preprocessing():
    image = Image.new("L", (200, 200))

    tensor = preprocess_scene_image(image)

    assert tensor.shape == (3, 160, 160)


def test_missing_checkpoint(tmp_path):
    with pytest.raises(FileNotFoundError):
        SceneClassifier(checkpoint_path=tmp_path / "missing.pt")


def test_scene_prediction():
    classifier = SceneClassifier.__new__(SceneClassifier)

    classifier.device = torch.device("cpu")

    classifier.transform = lambda image: torch.zeros(3, 160, 160)

    logits = torch.zeros(1, 10)
    logits[0, 5] = 10.0

    with patch.object(
        classifier,
        "model",
        create=True,
        return_value=logits,
    ):
        image = Image.new("RGB", (200, 200))

        result = classifier.predict(image)

    assert result["class_index"] == 5
    assert result["label"] == "landscape"
    assert 0 <= result["confidence"] <= 1

    assert sum(result["probabilities"].values()) == pytest.approx(1.0)
