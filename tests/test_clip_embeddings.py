"""Unit tests for CLIP multimodal embeddings."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

np = pytest.importorskip("numpy")
torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from PIL import Image  # noqa: E402

from visual_asset_intelligence.embeddings.clip import (  # noqa: E402
    CLIPEmbedder,
)


@pytest.fixture
def embedder(monkeypatch):
    """Create a CLIP embedder without downloading model weights."""

    processor = MagicMock()
    model = MagicMock()

    model.config = SimpleNamespace(
        projection_dim=512,
        text_config=SimpleNamespace(
            max_position_embeddings=77,
        ),
    )

    def process_inputs(
        images=None,
        text=None,
        **kwargs,
    ):
        if images is not None:
            return {"pixel_values": torch.zeros(len(images), 3, 224, 224)}

        return {
            "input_ids": torch.ones(len(text), 5, dtype=torch.long),
            "attention_mask": torch.ones(len(text), 5, dtype=torch.long),
        }

    processor.side_effect = process_inputs

    def image_features(pixel_values, **kwargs):
        return torch.ones(pixel_values.shape[0], 512)

    def text_features(input_ids, **kwargs):
        return torch.ones(input_ids.shape[0], 512)

    model.get_image_features.side_effect = image_features
    model.get_text_features.side_effect = text_features

    monkeypatch.setattr(
        "visual_asset_intelligence.embeddings.clip.CLIPProcessor.from_pretrained",
        lambda *args, **kwargs: processor,
    )

    monkeypatch.setattr(
        "visual_asset_intelligence.embeddings.clip.CLIPModel.from_pretrained",
        lambda *args, **kwargs: model,
    )

    return CLIPEmbedder()


@pytest.fixture
def sample_image():
    image = Image.new(
        "RGB",
        (128, 128),
        color="green",
    )

    yield image

    image.close()


def test_embedding_dimension(embedder):
    assert embedder.embedding_dim == 512


def test_image_embedding_shape(embedder, sample_image):
    vectors = embedder.embed_images([sample_image])

    assert vectors.shape == (1, 512)


def test_image_embedding_normalization(embedder, sample_image):
    vectors = embedder.embed_images([sample_image])

    assert np.allclose(
        np.linalg.norm(vectors, axis=1),
        1.0,
        atol=1e-4,
    )


def test_image_embedding_dtype(embedder, sample_image):
    vectors = embedder.embed_images([sample_image])

    assert vectors.dtype == np.float32


def test_image_batch(embedder, sample_image):
    vectors = embedder.embed_images([sample_image, sample_image, sample_image])

    assert vectors.shape == (3, 512)


def test_text_embedding_shape(embedder):
    vector = embedder.embed_text("A beautiful landscape")

    assert vector.shape == (512,)


def test_text_embedding_normalization(embedder):
    vector = embedder.embed_text("A modern building")

    assert np.isclose(
        np.linalg.norm(vector),
        1.0,
        atol=1e-4,
    )


def test_text_batch(embedder):
    vectors = embedder.embed_texts(["A landscape", "A building", "An animal"])

    assert vectors.shape == (3, 512)


def test_empty_image_batch(embedder):
    with pytest.raises(ValueError):
        embedder.embed_images([])


def test_empty_text_batch(embedder):
    with pytest.raises(ValueError):
        embedder.embed_texts([])


def test_blank_text(embedder):
    with pytest.raises(ValueError):
        embedder.embed_text("   ")


def test_grayscale_image(embedder):
    with Image.new("L", (128, 128)) as image:
        vectors = embedder.embed_images([image])

    assert vectors.shape == (1, 512)


def test_single_image_file(embedder, tmp_path):
    path = tmp_path / "sample.png"

    with Image.new("RGB", (128, 128)) as image:
        image.save(path)

    vector = embedder.embed_image(path)

    assert vector.shape == (512,)
    assert np.isfinite(vector).all()
