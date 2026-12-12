"""Tests for shared Qdrant client management."""

from unittest.mock import MagicMock

import pytest

pytest.importorskip("numpy")
pytest.importorskip("qdrant_client")

from qdrant_client import QdrantClient  # noqa: E402

from visual_asset_intelligence.database.vector_store_manager import (  # noqa: E402
    VectorStoreManager,
)


@pytest.fixture
def manager():
    client = QdrantClient(":memory:")

    vector_manager = VectorStoreManager(
        client=client,
    )

    yield vector_manager

    vector_manager.close()
    client.close()


def test_shared_client(manager):
    assert manager.dinov2_store.client is manager.clip_store.client


def test_dinov2_collection(manager):
    assert manager.dinov2_store.collection_name == "visual_assets_dinov2"


def test_clip_collection(manager):
    assert manager.clip_store.collection_name == "visual_assets_clip"


def test_vector_dimensions(manager):
    assert manager.dinov2_store.vector_size == 384
    assert manager.clip_store.vector_size == 512


def test_empty_collections(manager):
    assert manager.dinov2_store.count() == 0
    assert manager.clip_store.count() == 0


def test_external_client_remains_open():
    client = QdrantClient(":memory:")

    try:
        manager = VectorStoreManager(client=client)

        manager.close()

        collections = client.get_collections()

        assert len(collections.collections) == 2

    finally:
        client.close()


def test_owned_client_closed_once(monkeypatch):
    client = QdrantClient(":memory:")

    original_close = client.close

    client.close = MagicMock()

    monkeypatch.setattr(
        "visual_asset_intelligence.database.vector_store_manager.QdrantClient",
        lambda **kwargs: client,
    )

    try:
        manager = VectorStoreManager()

        manager.close()
        manager.close()

        client.close.assert_called_once()

    finally:
        original_close()
