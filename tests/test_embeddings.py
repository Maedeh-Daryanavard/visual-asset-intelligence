"""Tests for visual embedding components."""

from unittest.mock import Mock

import pytest
from PIL import Image

np = pytest.importorskip("numpy")
pytest.importorskip("torch")
pytest.importorskip("transformers")

from visual_asset_intelligence.embeddings.pipeline import (  # noqa: E402
    extract_embeddings,
)
from visual_asset_intelligence.ingestion.pipeline import (  # noqa: E402
    ingest_directory,
)
from visual_asset_intelligence.preprocessing.image import (  # noqa: E402
    load_rgb_image,
)


@pytest.fixture
def sample_assets(tmp_path):
    """Create temporary images for embedding tests."""

    for index, color in enumerate(["red", "green", "blue"]):
        path = tmp_path / f"image_{index}.png"

        Image.new("RGB", (64, 64), color).save(path)

    return ingest_directory(tmp_path)


@pytest.fixture
def mock_embedder():
    """Create an embedder without downloading a model."""

    embedder = Mock()
    embedder.model_name = "mock-dinov2"
    embedder.embedding_dim = 384

    def fake_embeddings(images):
        vectors = np.ones(
            (len(images), 384),
            dtype=np.float32,
        )

        return vectors / np.linalg.norm(
            vectors,
            axis=1,
            keepdims=True,
        )

    embedder.embed_images.side_effect = fake_embeddings

    return embedder


def test_rgb_conversion(tmp_path):
    path = tmp_path / "gray.png"

    Image.new("L", (64, 64)).save(path)

    image = load_rgb_image(path)

    assert image.mode == "RGB"


def test_embedding_shape(sample_assets, mock_embedder):
    vectors, records = extract_embeddings(
        sample_assets,
        mock_embedder,
        batch_size=2,
    )

    assert vectors.shape == (3, 384)
    assert len(records) == 3


def test_embedding_normalization(sample_assets, mock_embedder):
    vectors, _ = extract_embeddings(
        sample_assets,
        mock_embedder,
    )

    assert np.allclose(
        np.linalg.norm(vectors, axis=1),
        1.0,
    )


def test_embedding_metadata(sample_assets, mock_embedder):
    _, records = extract_embeddings(
        sample_assets,
        mock_embedder,
    )

    assert records[0].model_name == "mock-dinov2"
    assert records[0].embedding_dim == 384
    assert records[0].normalized is True
    assert records[0].asset_id == sample_assets[0].asset_id


def test_batch_processing(sample_assets, mock_embedder):
    extract_embeddings(
        sample_assets,
        mock_embedder,
        batch_size=2,
    )

    assert mock_embedder.embed_images.call_count == 2


def test_empty_assets(mock_embedder):
    vectors, records = extract_embeddings(
        [],
        mock_embedder,
    )

    assert vectors.shape == (0, 384)
    assert records == []


def test_invalid_batch_size(sample_assets, mock_embedder):
    with pytest.raises(ValueError):
        extract_embeddings(
            sample_assets,
            mock_embedder,
            batch_size=0,
        )
