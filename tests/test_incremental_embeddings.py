"""Tests for incremental embedding extraction."""

from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

np = pytest.importorskip("numpy")

from visual_asset_intelligence.embeddings import incremental  # noqa: E402
from visual_asset_intelligence.embeddings.cache import (  # noqa: E402
    EmbeddingCache,
)

TIMESTAMP = "2026-12-16T12:00:00+00:00"


@pytest.fixture
def assets():
    return [
        SimpleNamespace(
            asset_id=character * 64,
            filename=f"{character}.jpg",
            file_path=f"data/raw/images/{character}.jpg",
        )
        for character in ("a", "b", "c")
    ]


@pytest.fixture
def embedder():
    return SimpleNamespace(
        model_name="test-model",
        embedding_dim=3,
    )


@pytest.fixture
def cache(tmp_path):
    return EmbeddingCache(
        tmp_path,
        {"model": "test-model", "revision": "v1"},
        dimension=3,
    )


@pytest.fixture
def extractor(monkeypatch):
    def extract(batch, embedder, batch_size):
        vectors = np.array(
            [[1.0, 0.0, 0.0] for _ in batch],
            dtype=np.float32,
        )

        metadata = [
            SimpleNamespace(extracted_at=datetime.now(timezone.utc)) for _ in batch
        ]

        return vectors, metadata

    mock = Mock(side_effect=extract)

    monkeypatch.setattr(
        incremental,
        "extract_embeddings",
        mock,
    )

    return mock


def test_cold_cache(assets, embedder, cache, extractor):
    vectors, metadata, stats = incremental.extract_incrementally(
        assets,
        embedder,
        cache,
        batch_size=2,
    )

    assert vectors.shape == (3, 3)
    assert len(metadata) == 3
    assert stats.cache_hits == 0
    assert stats.cache_misses == 3
    assert stats.extracted == 3
    assert extractor.call_count == 2


def test_complete_cache_reuse(assets, embedder, cache, extractor):
    first, _, _ = incremental.extract_incrementally(assets, embedder, cache)

    extractor.reset_mock()

    second, _, stats = incremental.extract_incrementally(assets, embedder, cache)

    assert stats.cache_hits == 3
    assert stats.cache_misses == 0
    assert stats.extracted == 0

    extractor.assert_not_called()

    np.testing.assert_array_equal(first, second)


def test_partial_cache_reuse(assets, embedder, cache, extractor):
    cached_vector = np.array(
        [0.0, 1.0, 0.0],
        dtype=np.float32,
    )

    cache.put(
        assets[1].asset_id,
        cached_vector,
        TIMESTAMP,
    )

    vectors, metadata, stats = incremental.extract_incrementally(
        assets, embedder, cache
    )

    assert stats.cache_hits == 1
    assert stats.cache_misses == 2
    assert stats.extracted == 2

    extracted_assets = extractor.call_args.args[0]

    assert extracted_assets == [assets[0], assets[2]]

    np.testing.assert_array_equal(vectors[1], cached_vector)

    assert metadata[1].extracted_at.isoformat() == TIMESTAMP


def test_manifest_order_preserved(assets, embedder, cache, extractor):
    ordered = list(reversed(assets))

    _, metadata, _ = incremental.extract_incrementally(ordered, embedder, cache)

    assert [record.asset_id for record in metadata] == [
        asset.asset_id for asset in ordered
    ]

    assert [record.vector_index for record in metadata] == [0, 1, 2]


def test_duplicate_assets_rejected(assets, embedder, cache):
    with pytest.raises(ValueError, match="Duplicate"):
        incremental.extract_incrementally(
            [assets[0], assets[0]],
            embedder,
            cache,
        )


def test_empty_assets_rejected(embedder, cache):
    with pytest.raises(ValueError, match="No assets"):
        incremental.extract_incrementally([], embedder, cache)


@pytest.mark.parametrize("batch_size", [0, -1])
def test_invalid_batch_size(assets, embedder, cache, batch_size):
    with pytest.raises(ValueError, match="Batch size"):
        incremental.extract_incrementally(
            assets,
            embedder,
            cache,
            batch_size=batch_size,
        )


def test_dimension_mismatch(assets, embedder, cache):
    embedder.embedding_dim = 4

    with pytest.raises(ValueError, match="dimension"):
        incremental.extract_incrementally(assets, embedder, cache)


def test_recovery_after_interrupted_extraction(assets, embedder, cache, extractor):
    original = extractor.side_effect

    def interrupted(batch, embedder, batch_size):
        if batch[0].asset_id == assets[1].asset_id:
            raise RuntimeError("Simulated interruption")

        return original(batch, embedder, batch_size)

    extractor.side_effect = interrupted

    with pytest.raises(RuntimeError, match="interruption"):
        incremental.extract_incrementally(
            assets,
            embedder,
            cache,
            batch_size=1,
        )

    assert cache.get(assets[0].asset_id) is not None
    assert cache.get(assets[1].asset_id) is None

    extractor.side_effect = original
    extractor.reset_mock()

    _, _, stats = incremental.extract_incrementally(
        assets,
        embedder,
        cache,
        batch_size=1,
    )

    assert stats.cache_hits == 1
    assert stats.extracted == 2
    assert extractor.call_count == 2
