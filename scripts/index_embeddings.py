"""Index extracted visual embeddings in Qdrant."""

import argparse
import json
from pathlib import Path

import numpy as np

from visual_asset_intelligence.database.qdrant_store import (
    QdrantVectorStore,
)
from visual_asset_intelligence.schemas.embedding import EmbeddingMetadata


def main() -> None:
    parser = argparse.ArgumentParser(description="Index visual embeddings in Qdrant.")

    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path("outputs/embeddings"),
    )

    parser.add_argument(
        "--storage",
        type=Path,
        default=Path("qdrant_storage"),
    )

    args = parser.parse_args()

    vectors = np.load(
        args.input_dir / "vectors.npy",
        allow_pickle=False,
    )

    records = json.loads((args.input_dir / "metadata.json").read_text(encoding="utf-8"))

    metadata = [EmbeddingMetadata.model_validate(record) for record in records]

    store = QdrantVectorStore(storage_path=args.storage)

    try:
        before = store.count()

        indexed = store.upsert_embeddings(
            vectors,
            metadata,
        )

        after = store.count()

        print(f"Processed embeddings: {indexed}")
        print(f"Assets before indexing: {before}")
        print(f"Assets after indexing: {after}")
        print(f"New assets: {after - before}")

    finally:
        store.close()


if __name__ == "__main__":
    main()
