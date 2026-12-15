"""Persistent vector storage using Qdrant."""

from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

import numpy as np
from qdrant_client import QdrantClient, models

from visual_asset_intelligence.core.exceptions import (
    AssetNotFoundError,
)
from visual_asset_intelligence.schemas.embedding import EmbeddingMetadata

DEFAULT_COLLECTION = "visual_assets_dinov2"
DEFAULT_STORAGE = "qdrant_storage"
DEFAULT_MODEL = "facebook/dinov2-small"
EMBEDDING_DIM = 384

CLIP_COLLECTION = "visual_assets_clip"
CLIP_MODEL = "openai/clip-vit-base-patch32"
CLIP_EMBEDDING_DIM = 512


def generate_point_id(asset_id: str) -> str:
    """Generate a deterministic UUID from an asset identifier."""
    return str(uuid5(NAMESPACE_URL, asset_id))


class QdrantVectorStore:
    """Manage visual embeddings in a local Qdrant database."""

    def __init__(
        self,
        storage_path: str | Path = DEFAULT_STORAGE,
        collection_name: str = DEFAULT_COLLECTION,
        vector_size: int = EMBEDDING_DIM,
        client: QdrantClient | None = None,
        model_name: str = DEFAULT_MODEL,
    ) -> None:
        self.collection_name = collection_name
        self.vector_size = vector_size
        self.model_name = model_name
        self.client = (
            client if client is not None else QdrantClient(path=str(storage_path))
        )

        self._ensure_collection()

    def _ensure_collection(self) -> None:
        """Create or validate the vector collection."""

        if not self.client.collection_exists(self.collection_name):
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=models.VectorParams(
                    size=self.vector_size,
                    distance=models.Distance.COSINE,
                ),
            )
            return

        info = self.client.get_collection(self.collection_name)

        config = info.config.params.vectors

        if (
            not isinstance(config, models.VectorParams)
            or config.size != self.vector_size
            or config.distance != models.Distance.COSINE
        ):
            raise ValueError("Existing collection has incompatible configuration.")

    def upsert_embeddings(
        self,
        vectors: np.ndarray,
        metadata: list[EmbeddingMetadata],
        batch_size: int = 64,
    ) -> int:
        """Insert or update visual embeddings."""

        if batch_size <= 0:
            raise ValueError("Batch size must be positive.")

        if vectors.shape != (
            len(metadata),
            self.vector_size,
        ):
            raise ValueError("Vector shape and metadata are inconsistent.")

        if not np.isfinite(vectors).all():
            raise ValueError("Vectors contain invalid values.")

        if not np.allclose(
            np.linalg.norm(vectors, axis=1),
            1.0,
            atol=1e-4,
        ):
            raise ValueError("Vectors must be L2-normalized.")

        for index, record in enumerate(metadata):
            if (
                record.vector_index != index
                or record.embedding_dim != self.vector_size
                or record.model_name != self.model_name
                or not record.normalized
            ):
                raise ValueError("Incompatible embedding metadata.")

        for start in range(0, len(metadata), batch_size):
            end = min(start + batch_size, len(metadata))

            points = [
                models.PointStruct(
                    id=generate_point_id(metadata[index].asset_id),
                    vector=vectors[index].tolist(),
                    payload=metadata[index].model_dump(mode="json"),
                )
                for index in range(start, end)
            ]

            self.client.upsert(
                collection_name=self.collection_name,
                points=points,
                wait=True,
            )

        return len(metadata)

    def get_vector(
        self,
        asset_id: str,
    ) -> list[float]:
        """Retrieve the vector of an existing asset."""

        records = self.client.retrieve(
            collection_name=self.collection_name,
            ids=[generate_point_id(asset_id)],
            with_vectors=True,
            with_payload=False,
        )

        if not records:
            raise AssetNotFoundError(asset_id)

        vector = records[0].vector

        if not isinstance(vector, list):
            raise ValueError("Invalid stored vector.")

        return vector

    def count(self) -> int:
        """Return the number of indexed assets."""

        return self.client.count(
            collection_name=self.collection_name,
            exact=True,
        ).count

    def get_payload(self, asset_id: str) -> dict:
        """Retrieve metadata for an indexed asset."""

        records = self.client.retrieve(
            collection_name=self.collection_name,
            ids=[generate_point_id(asset_id)],
            with_payload=True,
            with_vectors=False,
        )

        if not records:
            raise AssetNotFoundError(asset_id)

        return records[0].payload or {}

    def close(self) -> None:
        """Release database resources."""

        self.client.close()
