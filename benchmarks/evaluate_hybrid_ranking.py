"""Evaluate hybrid retrieval ranking sensitivity."""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import torch

from visual_asset_intelligence.database.vector_store_manager import (
    VectorStoreManager,
)
from visual_asset_intelligence.ingestion.hashing import calculate_sha256
from visual_asset_intelligence.retrieval.hybrid_search import (
    HybridSearchEngine,
)
from visual_asset_intelligence.schemas.hybrid_search import (
    HybridSearchRequest,
)
from visual_asset_intelligence.schemas.uploaded_hybrid_search import (
    UploadedHybridSearchRequest,
)


def ranking_ids(result):
    return [item.asset_id for item in result.results]


def compare_rankings(reference, candidate):
    reference_ids = set(reference)
    candidate_ids = set(candidate)

    intersection = reference_ids & candidate_ids
    union = reference_ids | candidate_ids

    reference_positions = {
        asset_id: index for index, asset_id in enumerate(reference, start=1)
    }

    candidate_positions = {
        asset_id: index for index, asset_id in enumerate(candidate, start=1)
    }

    displacements = [
        abs(reference_positions[asset_id] - candidate_positions[asset_id])
        for asset_id in intersection
    ]

    return {
        "top_k_overlap": len(intersection),
        "overlap_ratio": (len(intersection) / len(reference) if reference else 0.0),
        "jaccard_similarity": (len(intersection) / len(union) if union else 1.0),
        "mean_rank_displacement": (
            sum(displacements) / len(displacements) if displacements else None
        ),
        "top_1_changed": (reference[:1] != candidate[:1]),
    }


def summarize_result(name, result):
    return {
        "experiment": name,
        "query_source": result.query_source,
        "visual_weight": result.visual_weight,
        "semantic_weight": result.semantic_weight,
        "rrf_k": result.rrf_k,
        "visual_candidates": result.visual_candidates,
        "semantic_candidates": result.semantic_candidates,
        "unique_candidates": result.unique_candidates,
        "count": result.count,
        "top_1": (result.results[0].filename if result.results else None),
        "fusion_latency_ms": result.fusion_latency_ms,
        "total_latency_ms": result.total_latency_ms,
        "ranking": ranking_ids(result),
        "results": [item.model_dump(mode="json") for item in result.results],
    }


def print_result(result):
    print(
        f"{result['experiment']:<25}"
        f"{str(result['top_1']):<15}"
        f"{result['unique_candidates']:>10}"
        f"{result['count']:>8}"
        f"{result['fusion_latency_ms']:>12.4f}"
    )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--indexed-image",
        type=Path,
        default=Path("data/raw/images/1042.jpg"),
    )
    parser.add_argument(
        "--uploaded-image",
        type=Path,
        default=Path("data/queries/modified_1042.png"),
    )
    parser.add_argument(
        "--query",
        default="A beautiful mountain landscape",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=4,
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/hybrid_ranking_evaluation.json"),
    )

    args = parser.parse_args()

    if args.threads < 1:
        parser.error("Threads must be positive.")

    for path in [
        args.indexed_image,
        args.uploaded_image,
    ]:
        if not path.is_file():
            parser.error(f"Image not found: {path}")

    torch.set_num_threads(args.threads)

    asset_id = calculate_sha256(args.indexed_image)

    manager = VectorStoreManager()
    engine = HybridSearchEngine(manager)

    report = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "threads": args.threads,
        "query": args.query,
        "indexed_image": args.indexed_image.name,
        "uploaded_image": args.uploaded_image.name,
        "experiments": {},
    }

    def run_search(
        source,
        visual_weight=0.5,
        semantic_weight=0.5,
        candidate_k=20,
        rrf_k=60,
    ):
        options = {
            "query": args.query,
            "top_k": 5,
            "candidate_k": candidate_k,
            "visual_weight": visual_weight,
            "semantic_weight": semantic_weight,
            "rrf_k": rrf_k,
        }

        if source == "indexed":
            return engine.search(
                HybridSearchRequest(
                    asset_id=asset_id,
                    **options,
                )
            )

        return engine.search_uploaded_image(
            image_path=args.uploaded_image,
            request=UploadedHybridSearchRequest(**options),
        )

    try:
        # Warm up both models before evaluation.
        run_search("uploaded")

        for source in ["indexed", "uploaded"]:
            print(f"\nSOURCE: {source.upper()}")

            visual_only = run_search(
                source,
                visual_weight=1.0,
                semantic_weight=0.0,
            )

            semantic_only = run_search(
                source,
                visual_weight=0.0,
                semantic_weight=1.0,
            )

            balanced = run_search(source)

            references = {
                "visual_only": ranking_ids(visual_only),
                "semantic_only": ranking_ids(semantic_only),
                "balanced": ranking_ids(balanced),
            }

            source_report = {
                "baselines": {
                    "visual_only": summarize_result(
                        "visual_only",
                        visual_only,
                    ),
                    "semantic_only": summarize_result(
                        "semantic_only",
                        semantic_only,
                    ),
                    "balanced": summarize_result(
                        "balanced",
                        balanced,
                    ),
                },
                "weight_sensitivity": [],
                "candidate_sensitivity": [],
                "rrf_sensitivity": [],
            }

            print("\nWEIGHT SENSITIVITY")

            print(
                f"{'Experiment':<25}"
                f"{'Top-1':<15}"
                f"{'Candidates':>10}"
                f"{'Count':>8}"
                f"{'Fusion ms':>12}"
            )

            for visual_weight in [
                0.0,
                0.1,
                0.2,
                0.3,
                0.4,
                0.5,
                0.6,
                0.7,
                0.8,
                0.9,
                1.0,
            ]:
                semantic_weight = round(
                    1.0 - visual_weight,
                    1,
                )

                result = run_search(
                    source,
                    visual_weight=visual_weight,
                    semantic_weight=semantic_weight,
                )

                name = f"V{visual_weight:.1f}_S{semantic_weight:.1f}"

                summary = summarize_result(
                    name,
                    result,
                )

                summary["comparisons"] = {
                    key: compare_rankings(
                        reference,
                        summary["ranking"],
                    )
                    for key, reference in references.items()
                }

                source_report["weight_sensitivity"].append(summary)

                print_result(summary)

            print("\nCANDIDATE SENSITIVITY")

            for candidate_k in [5, 10, 15, 20]:
                result = run_search(
                    source,
                    candidate_k=candidate_k,
                )

                summary = summarize_result(
                    f"candidate_k_{candidate_k}",
                    result,
                )

                summary["candidate_k"] = candidate_k

                summary["comparison_to_balanced"] = compare_rankings(
                    references["balanced"],
                    summary["ranking"],
                )

                source_report["candidate_sensitivity"].append(summary)

                print_result(summary)

            print("\nRRF SENSITIVITY")

            for rrf_k in [1, 10, 30, 60, 100]:
                result = run_search(
                    source,
                    rrf_k=rrf_k,
                )

                summary = summarize_result(
                    f"rrf_k_{rrf_k}",
                    result,
                )

                summary["comparison_to_balanced"] = compare_rankings(
                    references["balanced"],
                    summary["ranking"],
                )

                source_report["rrf_sensitivity"].append(summary)

                print_result(summary)

            report["experiments"][source] = source_report

    finally:
        manager.close()

    args.output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    args.output.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    print(f"\nReport saved to: {args.output}")


if __name__ == "__main__":
    main()
