"""Search for visually similar indexed images."""

import argparse
from pathlib import Path

from visual_asset_intelligence.database.qdrant_store import (
    QdrantVectorStore,
)
from visual_asset_intelligence.ingestion.hashing import calculate_sha256
from visual_asset_intelligence.retrieval.visual_search import (
    VisualSearchEngine,
)
from visual_asset_intelligence.schemas.retrieval import SearchRequest


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--image",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
    )

    parser.add_argument(
        "--include-self",
        action="store_true",
    )

    parser.add_argument(
        "--model-name",
        default=None,
    )

    parser.add_argument(
        "--score-threshold",
        type=float,
        default=None,
    )

    args = parser.parse_args()

    asset_id = calculate_sha256(args.image)

    request = SearchRequest(
        asset_id=asset_id,
        top_k=args.top_k,
        exclude_self=not args.include_self,
        model_name=args.model_name,
        score_threshold=args.score_threshold,
    )

    store = QdrantVectorStore()

    try:
        engine = VisualSearchEngine(store)
        response = engine.search(request)

        print(response.model_dump_json(indent=2))

    except KeyError:
        parser.exit(
            1,
            "Query image is not indexed.\n",
        )

    finally:
        store.close()


if __name__ == "__main__":
    main()
