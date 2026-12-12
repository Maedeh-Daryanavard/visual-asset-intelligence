"""Synchronize CLIP embedding metadata with PostgreSQL."""

import argparse
import json
from pathlib import Path

from visual_asset_intelligence.database.qdrant_store import (
    CLIP_COLLECTION,
    CLIP_EMBEDDING_DIM,
    CLIP_MODEL,
    DEFAULT_STORAGE,
    QdrantVectorStore,
)
from visual_asset_intelligence.database.session import (
    create_session,
)
from visual_asset_intelligence.schemas.image import (
    ImageMetadata,
)
from visual_asset_intelligence.services.metadata_sync import (
    synchronize_metadata,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Synchronize CLIP metadata with PostgreSQL."
    )

    parser.add_argument(
        "--metadata",
        type=Path,
        default=Path("outputs/image_metadata.json"),
    )

    parser.add_argument(
        "--storage",
        type=Path,
        default=Path(DEFAULT_STORAGE),
    )

    args = parser.parse_args()

    if not args.metadata.is_file():
        parser.error(f"Metadata file not found: {args.metadata}")

    raw_metadata = json.loads(args.metadata.read_text(encoding="utf-8"))

    assets = [ImageMetadata.model_validate(item) for item in raw_metadata]

    if not assets:
        parser.error("No asset metadata found.")

    store = QdrantVectorStore(
        storage_path=args.storage,
        collection_name=CLIP_COLLECTION,
        vector_size=CLIP_EMBEDDING_DIM,
        model_name=CLIP_MODEL,
    )

    try:
        indexed_vectors = store.count()

        if indexed_vectors == 0:
            parser.error("CLIP collection is empty.")

        with create_session() as session:
            with session.begin():
                result = synchronize_metadata(
                    session=session,
                    store=store,
                    assets=assets,
                )

        print(
            json.dumps(
                {
                    "model_name": CLIP_MODEL,
                    "collection": CLIP_COLLECTION,
                    "embedding_dim": CLIP_EMBEDDING_DIM,
                    "indexed_vectors": indexed_vectors,
                    "synchronization": result,
                },
                indent=2,
            )
        )

    finally:
        store.close()


if __name__ == "__main__":
    main()
