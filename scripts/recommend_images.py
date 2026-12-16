"""Command-line interface for context-aware image recommendations."""

import argparse
import json
import sys
from pathlib import Path
from typing import get_args
from uuid import UUID

import torch
from pydantic import ValidationError
from sqlalchemy.exc import SQLAlchemyError

from visual_asset_intelligence.core.config import get_settings
from visual_asset_intelligence.core.exceptions import (
    ProfileNotFoundError,
)
from visual_asset_intelligence.database.vector_store_manager import (
    VectorStoreManager,
)
from visual_asset_intelligence.ingestion.hashing import calculate_sha256
from visual_asset_intelligence.recommendation.engine import (
    RecommendationEngine,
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
from visual_asset_intelligence.schemas.preferences import (
    PreferenceProfile,
)
from visual_asset_intelligence.schemas.recommendation import (
    ContextMatchingMode,
    MissingPredictionPolicy,
    RecommendationRequest,
    RecommendationResponse,
    RecommendationWeights,
    SceneLabel,
)

DEFAULT_MODEL_NAME = "scene-aware-vit"


def build_parser() -> argparse.ArgumentParser:
    """Create the recommendation argument parser."""

    parser = argparse.ArgumentParser(
        description=(
            "Context-aware visual asset recommendation "
            "using multimodal retrieval and aesthetic intelligence."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Query inputs

    query_group = parser.add_argument_group("Query inputs")

    image_group = query_group.add_mutually_exclusive_group()

    image_group.add_argument(
        "--image",
        type=Path,
        help="Path to an already indexed image.",
    )

    image_group.add_argument(
        "--asset-id",
        help="SHA-256 identifier of an indexed image.",
    )

    query_group.add_argument(
        "--query",
        help="Natural-language search query.",
    )

    query_group.add_argument(
        "--include-self",
        action="store_true",
        help="Include the indexed query image in the results.",
    )

    # Retrieval configuration

    retrieval_group = parser.add_argument_group("Retrieval configuration")

    retrieval_group.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Number of final recommendations.",
    )

    retrieval_group.add_argument(
        "--candidate-k",
        type=int,
        default=20,
        help="Candidate pool size before recommendation reranking.",
    )

    retrieval_group.add_argument(
        "--visual-weight",
        type=float,
        default=0.5,
    )

    retrieval_group.add_argument(
        "--semantic-weight",
        type=float,
        default=0.5,
    )

    retrieval_group.add_argument(
        "--rrf-k",
        type=int,
        default=60,
    )

    # Recommendation configuration

    ranking_group = parser.add_argument_group("Recommendation configuration")

    ranking_group.add_argument(
        "--target-scene",
        choices=get_args(SceneLabel),
    )

    ranking_group.add_argument(
        "--retrieval-weight",
        type=float,
        default=None,
    )

    ranking_group.add_argument(
        "--aesthetic-weight",
        type=float,
        default=None,
    )

    ranking_group.add_argument(
        "--context-weight",
        type=float,
        default=None,
    )

    ranking_group.add_argument(
        "--context-mode",
        choices=get_args(ContextMatchingMode),
        default="exact",
    )

    ranking_group.add_argument(
        "--missing-policy",
        choices=get_args(MissingPredictionPolicy),
        default="retrieval_only",
    )

    # Model configuration

    model_group = parser.add_argument_group("Aesthetic model configuration")

    model_group.add_argument(
        "--model-name",
        default=DEFAULT_MODEL_NAME,
    )

    model_group.add_argument(
        "--model-version",
        help=(
            "Stored aesthetic model version. "
            "If omitted, resolve it from the configured IAQA checkpoint."
        ),
    )

    # Structured metadata filters

    filter_group = parser.add_argument_group("Structured metadata filters")

    filter_group.add_argument(
        "--filters",
        help="Metadata filters as a JSON object.",
    )

    filter_group.add_argument("--min-width", type=int)
    filter_group.add_argument("--max-width", type=int)
    filter_group.add_argument("--min-height", type=int)
    filter_group.add_argument("--max-height", type=int)

    filter_group.add_argument(
        "--image-format",
        choices=["JPEG", "PNG", "WEBP", "BMP"],
    )

    filter_group.add_argument(
        "--orientation",
        choices=["landscape", "portrait", "square"],
    )

    filter_group.add_argument(
        "--min-aspect-ratio",
        type=float,
    )

    filter_group.add_argument(
        "--max-aspect-ratio",
        type=float,
    )

    filter_group.add_argument(
        "--max-file-size-bytes",
        type=int,
    )

    # Runtime configuration

    runtime_group = parser.add_argument_group("Runtime configuration")

    runtime_group.add_argument(
        "--threads",
        type=int,
        default=4,
    )

    # Output configuration

    output_group = parser.add_argument_group("Output configuration")

    output_group.add_argument(
        "--output",
        type=Path,
        help="Optional path for the complete JSON response.",
    )

    output_group.add_argument(
        "--json",
        action="store_true",
        help="Print the complete JSON response.",
    )

    output_group.add_argument(
        "--explain",
        action="store_true",
        help="Display detailed ranking explanations.",
    )
    preference_group = parser.add_argument_group("User preference configuration")

    profile_source = preference_group.add_mutually_exclusive_group()

    profile_source.add_argument(
        "--profile-id",
        type=UUID,
        help="UUID of a stored preference profile.",
    )

    profile_source.add_argument(
        "--profile-json",
        type=Path,
        help="Path to an inline preference profile JSON file.",
    )

    preference_group.add_argument(
        "--preference-weight",
        type=float,
        default=None,
        help="Weight assigned to user preference matching.",
    )

    preference_group.add_argument(
        "--preference-missing-policy",
        choices=["strict", "available_only"],
        default="strict",
        help="Policy for missing aesthetic attributes.",
    )

    return parser


def resolve_model_version(
    model_name: str,
    model_version: str | None,
) -> str:
    """Resolve the model version without loading model weights."""

    if model_version is not None:
        version = model_version.strip()

        if not version:
            raise ValueError("Model version cannot be empty.")

        return version

    if model_name != DEFAULT_MODEL_NAME:
        raise ValueError(
            "An explicit --model-version is required for non-default aesthetic models."
        )

    checkpoint = get_settings().iaqa_checkpoint

    if not checkpoint.is_file():
        raise FileNotFoundError(
            f"IAQA checkpoint not found: {checkpoint}. "
            "Provide --model-version to use stored predictions "
            "without the checkpoint."
        )

    digest = calculate_sha256(checkpoint)

    return f"sha256-{digest}"


def resolve_asset_id(
    image: Path | None,
    asset_id: str | None,
) -> str | None:
    """Resolve an indexed image identifier."""

    if image is not None:
        if not image.is_file():
            raise FileNotFoundError(f"Image not found: {image}")

        return calculate_sha256(image)

    if asset_id is not None:
        return asset_id.strip()

    return None


def build_metadata_filters(
    args: argparse.Namespace,
) -> MetadataFilter | None:
    """Construct and validate optional metadata filters."""

    values = {}

    if args.filters is not None:
        parsed = json.loads(args.filters)

        if not isinstance(parsed, dict):
            raise ValueError("--filters must contain a JSON object.")

        values.update(parsed)

    supported_fields = set(MetadataFilter.model_fields)

    unknown_fields = set(values) - supported_fields

    if unknown_fields:
        raise ValueError(
            "Unknown metadata filters: " + ", ".join(sorted(unknown_fields))
        )

    for field in supported_fields:
        value = getattr(args, field, None)

        if value is not None:
            values[field] = value

    filters = MetadataFilter(**values)

    return filters if filters.is_active() else None


def load_preference_profile(
    path: Path | None,
) -> PreferenceProfile | None:
    """Load and validate an optional inline profile."""

    if path is None:
        return None

    if not path.is_file():
        raise FileNotFoundError(f"Preference profile file not found: {path}")

    return PreferenceProfile.model_validate_json(path.read_text(encoding="utf-8-sig"))


def build_request(
    args: argparse.Namespace,
) -> RecommendationRequest:
    """Convert command-line arguments into a validated request."""

    if args.threads < 1:
        raise ValueError("Threads must be positive.")

    asset_id = resolve_asset_id(
        args.image,
        args.asset_id,
    )

    filters = build_metadata_filters(args)

    retrieval_request = HybridSearchRequest(
        asset_id=asset_id,
        query=args.query,
        top_k=args.candidate_k,
        candidate_k=args.candidate_k,
        visual_weight=args.visual_weight,
        semantic_weight=args.semantic_weight,
        rrf_k=args.rrf_k,
        exclude_self=not args.include_self,
        filters=filters,
    )

    profile = load_preference_profile(getattr(args, "profile_json", None))

    profile_id = getattr(args, "profile_id", None)

    model_name = args.model_name.strip()

    model_version = resolve_model_version(
        model_name,
        args.model_version,
    )

    request_values = {
        "retrieval": retrieval_request,
        "top_k": args.top_k,
        "target_scene": args.target_scene,
        "context_matching_mode": args.context_mode,
        "aesthetic_model_name": model_name,
        "aesthetic_model_version": model_version,
        "missing_prediction_policy": args.missing_policy,
        "preference_profile": profile,
        "preference_profile_id": profile_id,
        "preference_missing_policy": getattr(
            args,
            "preference_missing_policy",
            "strict",
        ),
    }

    # Let the request schema select the appropriate defaults.
    default_request = RecommendationRequest.model_validate(request_values)

    weight_overrides = {
        "retrieval": args.retrieval_weight,
        "aesthetic": args.aesthetic_weight,
        "context": args.context_weight,
        "preference": getattr(
            args,
            "preference_weight",
            None,
        ),
    }

    explicit_weights = {
        name: value for name, value in weight_overrides.items() if value is not None
    }

    if not explicit_weights:
        return default_request

    weight_values = default_request.weights.model_dump()

    weight_values.update(explicit_weights)

    request_values["weights"] = RecommendationWeights(**weight_values)

    return RecommendationRequest.model_validate(request_values)


def format_optional_score(
    score: float | None,
) -> str:
    """Format an optional numeric score."""

    if score is None:
        return "N/A"

    return f"{score:.4f}"


def print_console_response(
    response: RecommendationResponse,
    explain: bool = False,
) -> None:
    """Display human-readable recommendations."""

    print()
    print("=" * 90)
    print("CONTEXT-AWARE VISUAL ASSET RECOMMENDATIONS")
    print("=" * 90)

    print(f"Query: {response.query or 'N/A'}")

    print(f"Query asset: {response.query_asset_id or 'N/A'}")

    print(f"Target scene: {response.target_scene or 'Not specified'}")

    print(f"Context mode: {response.context_matching_mode}")

    print(f"Aesthetic model: {response.aesthetic_model_name}")

    print(f"Model version: {response.aesthetic_model_version}")

    print(f"Missing prediction policy: {response.missing_prediction_policy}")
    print(f"Personalization active: {response.personalization_active}")

    if response.personalization_active:
        print(
            f"Preference profile: "
            f"{response.preference_profile_name or 'Inline profile'}"
        )

        print(f"Profile ID: {response.preference_profile_id or 'Not persisted'}")

        print(f"Preference missing policy: {response.preference_missing_policy}")

    print()
    print(f"Candidates: {response.candidate_count}")

    print(f"With predictions: {response.candidates_with_predictions}")

    print(f"Without predictions: {response.candidates_without_predictions}")

    print(f"Excluded candidates: {response.excluded_candidates}")

    print(f"Returned: {response.count}")

    print()
    print("-" * 90)

    print(
        f"{'Rank':<6}"
        f"{'Filename':<22}"
        f"{'Scene':<16}"
        f"{'Retrieval':>11}"
        f"{'Aesthetic':>11}"
        f"{'Final':>11}"
    )

    print("-" * 90)

    for result in response.results:
        print(
            f"{result.rank:<6}"
            f"{result.filename[:21]:<22}"
            f"{result.scene_label or 'N/A':<16}"
            f"{result.components.retrieval:>11.4f}"
            f"{format_optional_score(result.components.aesthetic):>11}"
            f"{result.recommendation_score:>11.4f}"
        )

        if explain:
            rank_change = result.retrieval_rank - result.rank

            print(f"  Original retrieval rank: {result.retrieval_rank}")

            print(f"  Rank change: {rank_change:+d}")

            print(f"  Prediction available: {result.aesthetic_prediction_available}")

            print(
                "  Effective weights: "
                f"retrieval={result.effective_weights.retrieval:.4f}, "
                f"aesthetic={result.effective_weights.aesthetic:.4f}, "
                f"context={result.effective_weights.context:.4f}, "
                f"preference={result.effective_weights.preference:.4f}"
            )

            print(
                "  Contributions: "
                f"retrieval={result.contributions.retrieval:.4f}, "
                f"aesthetic={result.contributions.aesthetic:.4f}, "
                f"context={result.contributions.context:.4f}, "
                f"preference={result.contributions.preference:.4f}"
            )

            if result.preference_match is not None:
                match = result.preference_match

                print(f"  Preference score: {format_optional_score(match.score)}")

                print(f"  Attribute coverage: {match.coverage:.1%}")

                print("  Attribute-level explanations:")

                for attribute in match.matches:
                    print(
                        f"    {attribute.attribute_name}: "
                        f"target={attribute.target:.2f}, "
                        f"normalized="
                        f"{format_optional_score(attribute.normalized_score)}, "
                        f"importance={attribute.importance:.2f}, "
                        f"similarity="
                        f"{format_optional_score(attribute.similarity)}, "
                        f"ranking_contribution="
                        f"{attribute.ranking_contribution:.4f}"
                    )

                if match.missing_attributes:
                    print(
                        "  Missing attributes: " + ", ".join(match.missing_attributes)
                    )

            for reason in result.explanation:
                print(f"  - {reason}")

            print()

    if not response.results:
        print("No eligible recommendations found.")

    print("-" * 90)
    print("PERFORMANCE")
    print("-" * 90)

    print(f"Retrieval: {response.retrieval_latency_ms:.4f} ms")

    print(f"Metadata: {response.metadata_latency_ms:.4f} ms")

    print(f"Reranking: {response.reranking_latency_ms:.4f} ms")

    print(f"Total: {response.total_latency_ms:.4f} ms")

    print("=" * 90)


def save_json_response(
    response: RecommendationResponse,
    output_path: Path,
) -> None:
    """Save the complete recommendation response."""

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path.write_text(
        response.model_dump_json(indent=2) + "\n",
        encoding="utf-8",
    )


def main(
    argv: list[str] | None = None,
) -> int:
    """Execute the recommendation CLI."""

    parser = build_parser()

    args = parser.parse_args(argv)

    try:
        request = build_request(args)

    except (ValidationError, ValueError, OSError) as error:
        parser.error(str(error))

    manager = None

    try:
        torch.set_num_threads(args.threads)

        manager = VectorStoreManager()

        hybrid_engine = HybridSearchEngine(manager)

        engine = RecommendationEngine(hybrid_engine)

        response = engine.recommend(request)

        if args.output is not None:
            save_json_response(
                response,
                args.output,
            )

        if args.json:
            print(response.model_dump_json(indent=2))

        else:
            print_console_response(
                response,
                explain=args.explain,
            )

        if args.output is not None:
            print(
                f"Report saved: {args.output}",
                file=sys.stderr,
            )

        return 0

    except ProfileNotFoundError as error:
        print(
            f"Error: {error}",
            file=sys.stderr,
        )

        return 1
    except KeyError as error:
        print(
            f"Error: query asset is not indexed: {error}",
            file=sys.stderr,
        )

        return 1

    except (
        OSError,
        RuntimeError,
        SQLAlchemyError,
        ImportError,
        ValueError,
    ) as error:
        print(
            f"Recommendation failed: {error}",
            file=sys.stderr,
        )

        return 1

    finally:
        if manager is not None:
            manager.close()


if __name__ == "__main__":
    raise SystemExit(main())
