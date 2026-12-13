"""Command-line interface for hybrid image retrieval."""

import argparse
from pathlib import Path

import torch
from pydantic import ValidationError

from visual_asset_intelligence.database.vector_store_manager import (
    VectorStoreManager,
)
from visual_asset_intelligence.ingestion.hashing import (
    calculate_sha256,
)
from visual_asset_intelligence.retrieval.hybrid_search import (
    HybridSearchEngine,
)
from visual_asset_intelligence.schemas.hybrid_search import (
    HybridSearchRequest,
)
from visual_asset_intelligence.schemas.metadata_filter import (
    MetadataFilter,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Hybrid visual and semantic image retrieval."
    )

    image_group = parser.add_mutually_exclusive_group()

    image_group.add_argument(
        "--image",
        type=Path,
        default=None,
    )

    image_group.add_argument(
        "--asset-id",
        default=None,
    )

    parser.add_argument(
        "--query",
        default=None,
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
    )

    parser.add_argument(
        "--candidate-k",
        type=int,
        default=20,
    )

    parser.add_argument(
        "--visual-weight",
        type=float,
        default=0.5,
    )

    parser.add_argument(
        "--semantic-weight",
        type=float,
        default=0.5,
    )

    parser.add_argument(
        "--rrf-k",
        type=int,
        default=60,
    )

    parser.add_argument(
        "--threads",
        type=int,
        default=4,
    )

    parser.add_argument(
        "--include-self",
        action="store_true",
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=None,
    )
    parser.add_argument(
        "--min-width",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--max-width",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--min-height",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--max-height",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--image-format",
        choices=["JPEG", "PNG", "WEBP", "BMP"],
        default=None,
    )

    parser.add_argument(
        "--orientation",
        choices=["landscape", "portrait", "square"],
        default=None,
    )

    parser.add_argument(
        "--min-aspect-ratio",
        type=float,
        default=None,
    )

    parser.add_argument(
        "--max-aspect-ratio",
        type=float,
        default=None,
    )

    parser.add_argument(
        "--max-file-size-bytes",
        type=int,
        default=None,
    )
    args = parser.parse_args()

    if args.threads < 1:
        parser.error("Threads must be positive.")

    torch.set_num_threads(args.threads)

    asset_id = args.asset_id

    if args.image is not None:
        if not args.image.is_file():
            parser.error(f"Image not found: {args.image}")

        asset_id = calculate_sha256(args.image)

    try:
        filters = MetadataFilter(
            min_width=args.min_width,
            max_width=args.max_width,
            min_height=args.min_height,
            max_height=args.max_height,
            image_format=args.image_format,
            orientation=args.orientation,
            min_aspect_ratio=args.min_aspect_ratio,
            max_aspect_ratio=args.max_aspect_ratio,
            max_file_size_bytes=args.max_file_size_bytes,
        )
        request = HybridSearchRequest(
            asset_id=asset_id,
            query=args.query,
            top_k=args.top_k,
            candidate_k=args.candidate_k,
            visual_weight=args.visual_weight,
            semantic_weight=args.semantic_weight,
            rrf_k=args.rrf_k,
            exclude_self=not args.include_self,
            filters=filters if filters.is_active() else None,
        )

    except ValidationError as error:
        parser.error(str(error))

    manager = VectorStoreManager()

    try:
        engine = HybridSearchEngine(manager)

        response = engine.search(request)

        result_json = response.model_dump_json(
            indent=2,
        )

        print(result_json)

        if args.output is not None:
            args.output.parent.mkdir(
                parents=True,
                exist_ok=True,
            )

            args.output.write_text(
                result_json,
                encoding="utf-8",
            )

    except KeyError as error:
        parser.exit(
            status=1,
            message=f"Asset not indexed: {error}\n",
        )

    finally:
        manager.close()


if __name__ == "__main__":
    main()
