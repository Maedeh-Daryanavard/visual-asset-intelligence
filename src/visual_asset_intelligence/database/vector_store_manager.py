"""Manage multiple vector stores through a shared Qdrant client."""

from pathlib import Path
from threading import RLock

from qdrant_client import QdrantClient

from visual_asset_intelligence.database.qdrant_store import (
    CLIP_COLLECTION,
    CLIP_EMBEDDING_DIM,
    CLIP_MODEL,
    DEFAULT_STORAGE,
    QdrantVectorStore,
)


class VectorStoreManager:
    """Manage DINOv2 and CLIP collections using one client."""

    def __init__(
        self,
        storage_path: str | Path = DEFAULT_STORAGE,
        client: QdrantClient | None = None,
    ) -> None:
        self._owns_client = client is None
        self._closed = False
        self.lock = RLock()

        self.client = (
            client
            if client is not None
            else QdrantClient(
                path=str(storage_path),
                force_disable_check_same_thread=True,
            )
        )

        try:
            self.dinov2_store = QdrantVectorStore(
                client=self.client,
            )

            self.clip_store = QdrantVectorStore(
                client=self.client,
                collection_name=CLIP_COLLECTION,
                vector_size=CLIP_EMBEDDING_DIM,
                model_name=CLIP_MODEL,
            )

        except Exception:
            if self._owns_client:
                self.client.close()
            raise

    def close(self) -> None:
        """Close the owned client once."""

        with self.lock:
            if not self._closed:
                if self._owns_client:
                    self.client.close()

                self._closed = True
