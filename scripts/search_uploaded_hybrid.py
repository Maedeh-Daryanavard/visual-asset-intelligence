"""Hybrid retrieval using an external query image."""

import argparse
from pathlib import Path

import torch
from pydantic import ValidationError

from visual_asset_intelligence.database.vector_store_manager import (
    VectorStoreManager,
)
from visual_asset_intelligence.ingestion.validator import (
    ImageValidationError,
)
from visual_asset_intelligence.retrieval.hybrid_search import (
    HybridSearchEngine,
)
from visual_asset_intelligence.schemas.metadata_filter import (
    MetadataFilter,
)
from visual_asset_intelligence.schemas.uploaded_hybrid_search import (
    UploadedHybridSearchRequest,
)


def main() -> None:

    parser = argparse.ArgumentParser(
        description="Hybrid retrieval with an external image."
    )

    parser.add_argument(
        "--image",
        type=Path,
        required=True,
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
        "--orientation",
        choices=[
            "landscape",
            "portrait",
            "square",
        ],
        default=None,
    )

    parser.add_argument(
        "--image-format",
        choices=[
            "JPEG",
            "PNG",
            "WEBP",
            "BMP",
        ],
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

    parser.add_argument(
        "--output",
        type=Path,
        default=None,
    )

    args = parser.parse_args()

    if args.threads < 1:
        parser.error("--threads must be positive.")

    if not args.image.is_file():
        parser.error(f"Image not found: {args.image}")

    torch.set_num_threads(
        args.threads,
    )

    try:
        filters = MetadataFilter(
            orientation=args.orientation,
            image_format=args.image_format,
            min_width=args.min_width,
            max_width=args.max_width,
            min_height=args.min_height,
            max_height=args.max_height,
            min_aspect_ratio=args.min_aspect_ratio,
            max_aspect_ratio=args.max_aspect_ratio,
            max_file_size_bytes=args.max_file_size_bytes,
        )

        request = UploadedHybridSearchRequest(
            query=args.query,
            top_k=args.top_k,
            candidate_k=args.candidate_k,
            visual_weight=args.visual_weight,
            semantic_weight=args.semantic_weight,
            rrf_k=args.rrf_k,
            exclude_self=not args.include_self,
            filters=(filters if filters.is_active() else None),
        )

    except ValidationError as exc:
        parser.error(str(exc))

    manager = VectorStoreManager()

    try:
        engine = HybridSearchEngine(
            manager,
        )

        response = engine.search_uploaded_image(
            image_path=args.image,
            request=request,
        )

        result = response.model_dump_json(
            indent=2,
        )

        print(result)

        if args.output is not None:
            args.output.parent.mkdir(
                parents=True,
                exist_ok=True,
            )

            args.output.write_text(
                result,
                encoding="utf-8",
            )

    except ImageValidationError as exc:
        parser.exit(
            1,
            f"Invalid image: {exc}\n",
        )

    finally:
        manager.close()


if __name__ == "__main__":
    main()
