"""Tests for strict manifest-based ingestion."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from visual_asset_intelligence.ingestion import manifest


@pytest.fixture
def dataset(tmp_path, monkeypatch):
    image_dir = tmp_path / "data/raw/images"
    image_dir.mkdir(parents=True)

    for name in ("a.jpg", "b.jpg", "extra.jpg"):
        (image_dir / name).write_bytes(b"test")

    samples = [
        {
            "asset_id": "b" * 64,
            "relative_path": "data/raw/images/b.jpg",
        },
        {
            "asset_id": "a" * 64,
            "relative_path": "data/raw/images/a.jpg",
        },
    ]

    document = {
        "sample_size": 2,
        "samples": samples,
    }

    verifier = Mock(return_value=document)

    monkeypatch.setattr(manifest, "verify_manifest", verifier)

    def ingest(path):
        return SimpleNamespace(
            asset_id=path.stem * 64,
            filename=path.name,
        )

    ingestion = Mock(side_effect=ingest)

    monkeypatch.setattr(manifest, "ingest_image", ingestion)

    return document, verifier, ingestion


def test_only_manifest_assets_ingested(tmp_path, dataset):
    _, verifier, ingestion = dataset

    manifest_path = tmp_path / "manifest.json"

    assets = manifest.ingest_manifest(manifest_path, tmp_path)

    assert len(assets) == 2

    assert [asset.filename for asset in assets] == [
        "b.jpg",
        "a.jpg",
    ]

    verifier.assert_called_once_with(
        manifest_path,
        tmp_path.resolve(),
    )

    assert ingestion.call_count == 2


def test_manifest_order_preserved(tmp_path, dataset):
    assets = manifest.ingest_manifest(
        tmp_path / "manifest.json",
        tmp_path,
    )

    assert [asset.asset_id for asset in assets] == [
        "b" * 64,
        "a" * 64,
    ]


def test_fingerprint_mismatch_rejected(tmp_path, dataset):
    document, _, _ = dataset

    document["samples"][0]["asset_id"] = "c" * 64

    with pytest.raises(ValueError, match="fingerprint mismatch"):
        manifest.ingest_manifest(
            tmp_path / "manifest.json",
            tmp_path,
        )


def test_incomplete_ingestion_rejected(tmp_path, dataset):
    document, _, _ = dataset

    document["sample_size"] = 3

    with pytest.raises(RuntimeError, match="incomplete"):
        manifest.ingest_manifest(
            tmp_path / "manifest.json",
            tmp_path,
        )


def test_invalid_manifest_stops_ingestion(tmp_path, dataset):
    _, verifier, ingestion = dataset

    verifier.side_effect = ValueError("Invalid manifest")

    with pytest.raises(ValueError, match="Invalid manifest"):
        manifest.ingest_manifest(
            tmp_path / "manifest.json",
            tmp_path,
        )

    ingestion.assert_not_called()


def test_ingestion_failure_propagates(tmp_path, dataset):
    _, _, ingestion = dataset

    ingestion.side_effect = OSError("Image cannot be read")

    with pytest.raises(OSError, match="cannot be read"):
        manifest.ingest_manifest(
            tmp_path / "manifest.json",
            tmp_path,
        )
