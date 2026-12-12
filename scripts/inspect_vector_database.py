"""Inspect collections in the local Qdrant database."""

import argparse
import json
from pathlib import Path

from qdrant_client import QdrantClient


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--storage",
        type=Path,
        default=Path("qdrant_storage"),
    )

    args = parser.parse_args()

    client = QdrantClient(path=str(args.storage))

    try:
        collections = client.get_collections().collections

        results = []

        for collection in collections:
            name = collection.name

            info = client.get_collection(name)

            count = client.count(
                collection_name=name,
                exact=True,
            ).count

            vectors = info.config.params.vectors

            results.append(
                {
                    "collection": name,
                    "indexed_vectors": count,
                    "vector_configuration": (
                        vectors.model_dump(mode="json")
                        if hasattr(vectors, "model_dump")
                        else str(vectors)
                    ),
                }
            )

        print(json.dumps(results, indent=2))

    finally:
        client.close()


if __name__ == "__main__":
    main()
