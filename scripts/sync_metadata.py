"""Synchronize local visual metadata with PostgreSQL."""

import argparse
import json
from pathlib import Path

from visual_asset_intelligence.database.qdrant_store import (
    QdrantVectorStore,
)
from visual_asset_intelligence.database.session import create_session
from visual_asset_intelligence.schemas.image import ImageMetadata
from visual_asset_intelligence.services.metadata_sync import (
    synchronize_metadata,
)


def main() -> None:
    """Run metadata synchronization."""

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--metadata",
        type=Path,
        default=Path("outputs/image_metadata.json"),
    )
    parser.add_argument(
        "--storage",
        type=str,
        default="qdrant_storage",
        help="Qdrant local storage directory.",
    )

    args = parser.parse_args()

    records = json.loads(args.metadata.read_text(encoding="utf-8"))

    assets = [ImageMetadata.model_validate(record) for record in records]

    store = QdrantVectorStore(storage_path=args.storage)

    try:
        with create_session() as session:
            with session.begin():
                result = synchronize_metadata(
                    session,
                    store,
                    assets,
                )

        print(json.dumps(result, indent=2))

    finally:
        store.close()


if __name__ == "__main__":
    main()
