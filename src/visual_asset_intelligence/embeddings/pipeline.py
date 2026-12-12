"""Batch visual embedding extraction pipeline."""

import logging
from datetime import datetime, timezone

import numpy as np

from visual_asset_intelligence.embeddings.protocols import ImageEmbedder

# from visual_asset_intelligence.embeddings.dinov2 import DINOv2Embedder
from visual_asset_intelligence.preprocessing.image import load_rgb_image
from visual_asset_intelligence.schemas.embedding import EmbeddingMetadata
from visual_asset_intelligence.schemas.image import ImageMetadata

logger = logging.getLogger(__name__)


def extract_embeddings(
    assets: list[ImageMetadata],
    embedder: ImageEmbedder,
    # embedder: DINOv2Embedder,
    batch_size: int = 4,
) -> tuple[np.ndarray, list[EmbeddingMetadata]]:
    """Extract visual embeddings from ingested assets."""

    if batch_size <= 0:
        raise ValueError("Batch size must be positive.")

    vectors: list[np.ndarray] = []
    records: list[EmbeddingMetadata] = []

    for start in range(0, len(assets), batch_size):
        batch = assets[start : start + batch_size]

        images = [load_rgb_image(asset.file_path) for asset in batch]

        batch_vectors = embedder.embed_images(images)

        for asset, vector in zip(batch, batch_vectors, strict=True):
            records.append(
                EmbeddingMetadata(
                    asset_id=asset.asset_id,
                    filename=asset.filename,
                    file_path=asset.file_path,
                    model_name=embedder.model_name,
                    embedding_dim=embedder.embedding_dim,
                    normalized=True,
                    vector_index=len(vectors),
                    extracted_at=datetime.now(timezone.utc),
                )
            )

            vectors.append(vector)

        logger.info(
            "Processed %d/%d images",
            len(vectors),
            len(assets),
        )

    if not vectors:
        return (
            np.empty(
                (0, embedder.embedding_dim),
                dtype=np.float32,
            ),
            records,
        )

    return np.stack(vectors), records
