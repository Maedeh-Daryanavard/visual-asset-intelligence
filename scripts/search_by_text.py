"""Search indexed images using natural-language queries."""

import argparse

import torch

from visual_asset_intelligence.database.vector_store_manager import (
    VectorStoreManager,
)
from visual_asset_intelligence.retrieval.semantic_search import (
    SemanticSearchEngine,
)
from visual_asset_intelligence.schemas.semantic_search import (
    TextSearchRequest,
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
        "--score-threshold",
        type=float,
        default=None,
    )

    parser.add_argument(
        "--threads",
        type=int,
        default=8,
    )

    args = parser.parse_args()

    if args.threads < 1:
        parser.error("Threads must be positive.")

    try:
        request = TextSearchRequest(
            query=args.query,
            top_k=args.top_k,
            score_threshold=args.score_threshold,
        )
    except ValueError as exc:
        parser.error(str(exc))

    torch.set_num_threads(args.threads)

    manager = VectorStoreManager()

    try:
        engine = SemanticSearchEngine(
            store=manager.clip_store,
            lock=manager.lock,
        )

        response = engine.search(request)

        print(
            response.model_dump_json(
                indent=2,
            )
        )

    finally:
        manager.close()


if __name__ == "__main__":
    main()
