"""Tests for the versioned embedding cache."""

import pytest

np = pytest.importorskip("numpy")

from visual_asset_intelligence.embeddings.cache import (  # noqa: E402
    EmbeddingCache,
    configuration_hash,
    validate_vector,
)

ASSET_ID = "a" * 64
TIMESTAMP = "2026-12-16T12:00:00+00:00"


@pytest.fixture
def cache(tmp_path):
    return EmbeddingCache(
        tmp_path,
        {"model": "test-model", "revision": "v1"},
        dimension=3,
    )


@pytest.fixture
def vector():
    return np.array([1.0, 0.0, 0.0], dtype=np.float32)


def test_cache_miss(cache):
    assert cache.get(ASSET_ID) is None


def test_cache_round_trip(cache, vector):
    cache.put(ASSET_ID, vector, TIMESTAMP)

    restored, timestamp = cache.get(ASSET_ID)

    np.testing.assert_array_equal(restored, vector)
    assert timestamp == TIMESTAMP


def test_cache_persistence(tmp_path, cache, vector):
    cache.put(ASSET_ID, vector, TIMESTAMP)

    restored_cache = EmbeddingCache(
        tmp_path,
        {"model": "test-model", "revision": "v1"},
        dimension=3,
    )

    assert restored_cache.get(ASSET_ID) is not None


def test_model_version_isolation(tmp_path, cache, vector):
    cache.put(ASSET_ID, vector, TIMESTAMP)

    new_cache = EmbeddingCache(
        tmp_path,
        {"model": "test-model", "revision": "v2"},
        dimension=3,
    )

    assert new_cache.namespace != cache.namespace
    assert new_cache.get(ASSET_ID) is None


def test_corrupted_cache_entry(cache):
    cache.path_for(ASSET_ID).write_bytes(b"invalid file")

    assert cache.get(ASSET_ID) is None


def test_cache_recovery(cache, vector):
    cache.path_for(ASSET_ID).write_bytes(b"invalid file")

    cache.put(ASSET_ID, vector, TIMESTAMP)

    assert cache.get(ASSET_ID) is not None


def test_invalid_asset_id(cache):
    with pytest.raises(ValueError):
        cache.path_for("../invalid")


def test_configuration_hash_deterministic():
    assert configuration_hash({"a": 1, "b": 2}) == configuration_hash({"b": 2, "a": 1})


@pytest.mark.parametrize(
    "values",
    [
        [1.0, 0.0],
        [0.0, 0.0, 0.0],
        [2.0, 0.0, 0.0],
        [float("nan"), 0.0, 0.0],
        [float("inf"), 0.0, 0.0],
    ],
)
def test_invalid_vector(values):
    with pytest.raises(ValueError):
        validate_vector(np.array(values), 3)


def test_valid_vector(vector):
    result = validate_vector(vector, 3)

    assert result.dtype == np.float32
    assert result.shape == (3,)


def test_cache_rejects_invalid_vector(cache):
    with pytest.raises(ValueError):
        cache.put(
            ASSET_ID,
            np.zeros(3),
            TIMESTAMP,
        )
