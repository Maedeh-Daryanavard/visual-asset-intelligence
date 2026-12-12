"""Run an initial CLIP text-to-image retrieval smoke test."""

import argparse

import torch
from qdrant_client import QdrantClient

from visual_asset_intelligence.database.qdrant_store import (
    CLIP_COLLECTION,
)
from visual_asset_intelligence.embeddings.clip import (
    CLIPEmbedder,
)


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--query",
        required=True,
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
    )

    parser.add_argument(
        "--threads",
        type=int,
        default=8,
    )

    args = parser.parse_args()

    if not args.query.strip():
        parser.error("Query must not be empty.")

    if not 1 <= args.top_k <= 100:
        parser.error("--top-k must be between 1 and 100.")

    if args.threads < 1:
        parser.error("--threads must be positive.")

    torch.set_num_threads(args.threads)

    embedder = CLIPEmbedder()

    query_vector = embedder.embed_text(args.query)

    client = QdrantClient(path="qdrant_storage")

    try:
        response = client.query_points(
            collection_name=CLIP_COLLECTION,
            query=query_vector.tolist(),
            limit=args.top_k,
            with_payload=True,
            with_vectors=False,
        )

        print(f"\nQuery: {args.query}")
        print("\nRetrieved images:\n")

        for rank, point in enumerate(
            response.points,
            start=1,
        ):
            payload = point.payload or {}

            print(
                f"{rank}. "
                f"{payload.get('filename', 'Unknown')} "
                f"| Score: {point.score:.4f}"
            )

            print(f"   Path: {payload.get('file_path', '')}")

    finally:
        client.close()


if __name__ == "__main__":
    main()
