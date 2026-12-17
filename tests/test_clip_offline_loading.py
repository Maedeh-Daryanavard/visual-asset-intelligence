"""Regression tests for the pinned, cache-only CLIP loader."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

pytest.importorskip("numpy")
pytest.importorskip("torch")
pytest.importorskip("transformers")

from visual_asset_intelligence.embeddings import clip  # noqa: E402


@pytest.fixture
def loaders(monkeypatch, tmp_path):
    """Replace all download and model-loading entry points with local mocks."""
    config_path = str(tmp_path / "config")
    weights_path = str(tmp_path / "weights")
    config = SimpleNamespace(projection_dim=512)
    model = MagicMock(config=config)
    snapshots = MagicMock(side_effect=[config_path, weights_path])
    processor_loader = MagicMock()
    config_loader = MagicMock(return_value=config)
    model_loader = MagicMock(return_value=model)

    monkeypatch.setattr(clip, "snapshot_download", snapshots)
    monkeypatch.setattr(clip.CLIPProcessor, "from_pretrained", processor_loader)
    monkeypatch.setattr(clip.CLIPConfig, "from_pretrained", config_loader)
    monkeypatch.setattr(clip.CLIPModel, "from_pretrained", model_loader)

    return SimpleNamespace(
        snapshots=snapshots,
        processor_loader=processor_loader,
        config_loader=config_loader,
        model_loader=model_loader,
        config_path=config_path,
        weights_path=weights_path,
        config=config,
        model=model,
    )


def test_default_clip_uses_pinned_cache_only_snapshots(monkeypatch, loaders):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    embedder = clip.CLIPEmbedder(device="cpu")

    calls = loaders.snapshots.call_args_list
    assert len(calls) == 2
    for call, revision in zip(
        calls,
        (
            "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268",
            "c237dc49a33fc61debc9276459120b7eac67e7ef",
        ),
        strict=True,
    ):
        repo = call.args[0] if call.args else call.kwargs["repo_id"]
        assert repo == "openai/clip-vit-base-patch32"
        assert call.kwargs["revision"] == revision
        assert call.kwargs["local_files_only"] is True

    loaders.processor_loader.assert_called_once_with(
        loaders.config_path, use_fast=False, local_files_only=True
    )
    loaders.config_loader.assert_called_once_with(
        loaders.config_path, local_files_only=True
    )
    loaders.model_loader.assert_called_once_with(
        loaders.weights_path,
        config=loaders.config,
        use_safetensors=True,
        local_files_only=True,
    )
    assert embedder.embedding_dim == 512


def test_missing_offline_snapshot_does_not_fall_back(monkeypatch, loaders):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    loaders.snapshots.side_effect = OSError("Missing cached snapshot")

    with pytest.raises(OSError, match="Missing cached snapshot"):
        clip.CLIPEmbedder(device="cpu")

    loaders.processor_loader.assert_not_called()
    loaders.model_loader.assert_not_called()


def test_online_default_keeps_existing_load_path(monkeypatch, loaders):
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    clip.CLIPEmbedder(device="cpu")

    loaders.snapshots.assert_not_called()
    loaders.processor_loader.assert_called_once_with(
        "openai/clip-vit-base-patch32", use_fast=False
    )
    loaders.model_loader.assert_called_once_with(
        "openai/clip-vit-base-patch32", use_safetensors=True
    )
