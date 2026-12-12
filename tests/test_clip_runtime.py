"""Tests for CLIP lazy loading and model reuse."""

from unittest.mock import MagicMock

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("torch")
pytest.importorskip("transformers")

from visual_asset_intelligence.services import (  # noqa: E402
    clip_runtime,
)


@pytest.fixture
def mock_model(monkeypatch):
    model = MagicMock()

    vector = np.zeros(512, dtype=np.float32)
    vector[0] = 1.0

    model.embed_text.return_value = vector

    factory = MagicMock(return_value=model)

    monkeypatch.setattr(
        clip_runtime,
        "_model",
        None,
    )

    monkeypatch.setattr(
        "visual_asset_intelligence.embeddings.clip.CLIPEmbedder",
        factory,
    )

    return model, factory


def test_initial_model_not_loaded(mock_model):
    assert clip_runtime.is_clip_loaded() is False


def test_lazy_loading(mock_model):
    _, factory = mock_model

    clip_runtime.get_clip_embedder()

    factory.assert_called_once()

    assert clip_runtime.is_clip_loaded() is True


def test_model_reuse(mock_model):
    _, factory = mock_model

    first = clip_runtime.get_clip_embedder()
    second = clip_runtime.get_clip_embedder()

    assert first is second

    factory.assert_called_once()


def test_text_encoding(mock_model):
    vector = clip_runtime.embed_text_query("A mountain landscape")

    assert vector.shape == (512,)
    assert vector.dtype == np.float32
    assert np.isclose(np.linalg.norm(vector), 1.0)


def test_blank_query(mock_model):
    _, factory = mock_model

    with pytest.raises(ValueError):
        clip_runtime.embed_text_query("   ")

    factory.assert_not_called()


def test_multiple_queries_reuse_model(mock_model):
    model, factory = mock_model

    clip_runtime.embed_text_query("A mountain")
    clip_runtime.embed_text_query("A building")

    factory.assert_called_once()

    assert model.embed_text.call_count == 2
