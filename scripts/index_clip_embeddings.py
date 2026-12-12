"""Index CLIP embeddings in the Qdrant vector database."""

import argparse
import json
from pathlib import Path

import numpy as np

from visual_asset_intelligence.database.qdrant_store import (
    CLIP_COLLECTION,
    CLIP_EMBEDDING_DIM,
    CLIP_MODEL,
    QdrantVectorStore,
)
from visual_asset_intelligence.schemas.embedding import (
    EmbeddingMetadata,
)


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path("outputs/clip_embeddings"),
    )

    parser.add_argument(
        "--storage",
        type=Path,
        default=Path("qdrant_storage"),
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
    )

    args = parser.parse_args()

    if args.batch_size < 1:
        parser.error("Batch size must be positive.")

    vectors_path = args.input_dir / "vectors.npy"
    metadata_path = args.input_dir / "metadata.json"

    if not vectors_path.is_file():
        parser.error(f"Missing file: {vectors_path}")

    if not metadata_path.is_file():
        parser.error(f"Missing file: {metadata_path}")

    vectors = np.load(
        vectors_path,
        allow_pickle=False,
    )

    raw_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))

    metadata = [EmbeddingMetadata.model_validate(item) for item in raw_metadata]

    if not metadata:
        parser.error("No embedding metadata found.")

    expected_shape = (
        len(metadata),
        CLIP_EMBEDDING_DIM,
    )

    if vectors.shape != expected_shape:
        parser.error(f"Expected shape {expected_shape}, received {vectors.shape}.")

    if not np.isfinite(vectors).all():
        parser.error("Vectors contain non-finite values.")

    if not np.allclose(
        np.linalg.norm(vectors, axis=1),
        1.0,
        atol=1e-4,
    ):
        parser.error("Vectors must be normalized.")

    if any(item.model_name != CLIP_MODEL for item in metadata):
        parser.error("Unexpected embedding model.")

    store = QdrantVectorStore(
        storage_path=args.storage,
        collection_name=CLIP_COLLECTION,
        vector_size=CLIP_EMBEDDING_DIM,
        model_name=CLIP_MODEL,
    )

    try:
        count_before = store.count()

        processed = store.upsert_embeddings(
            vectors=vectors,
            metadata=metadata,
            batch_size=args.batch_size,
        )

        count_after = store.count()

        results = {
            "model": CLIP_MODEL,
            "collection": CLIP_COLLECTION,
            "embedding_dim": CLIP_EMBEDDING_DIM,
            "processed_vectors": processed,
            "count_before": count_before,
            "count_after": count_after,
            "new_vectors": count_after - count_before,
        }

        print(json.dumps(results, indent=2))

    finally:
        store.close()


if __name__ == "__main__":
    main()
