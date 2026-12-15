"""Benchmark the integrated recommendation engine on CPU."""

import argparse
import json
import platform
from pathlib import Path
from statistics import median_low
from time import perf_counter

import numpy as np
import psutil
import torch
from sqlalchemy import select, text

from visual_asset_intelligence.database.models import Asset
from visual_asset_intelligence.database.session import create_session
from visual_asset_intelligence.database.vector_store_manager import (
    VectorStoreManager,
)
from visual_asset_intelligence.recommendation.engine import (
    RecommendationEngine,
)
from visual_asset_intelligence.retrieval.hybrid_search import (
    HybridSearchEngine,
)
from visual_asset_intelligence.schemas.recommendation import (
    RecommendationRequest,
)

MODEL_NAME = "scene-aware-vit"

MODEL_VERSION = (
    "sha256-2fd39c2e131d57cea0b2b6d54a98bcc83a1c008e07229cecb609cf5e7fe2c0fe"
)

QUERY = "A beautiful mountain landscape"

UNAVAILABLE_VERSION = "benchmark-unavailable-model-version"

PROCESS = psutil.Process()


def memory_mib():
    """Return current process resident memory."""

    return PROCESS.memory_info().rss / (1024**2)


def load_environment():
    """Read the benchmark dataset metadata."""

    with create_session() as session:
        database = session.scalar(text("SELECT current_database()"))

        assert database == "visual_asset_intelligence"

        records = session.scalars(select(Asset).order_by(Asset.asset_id)).all()

        query_ids = [
            record.asset_id for record in records if record.filename == "1042.jpg"
        ]

        assert len(query_ids) == 1

        asset_id = query_ids[0]

        median_size = median_low(
            [
                record.file_size_bytes
                for record in records
                if record.asset_id != asset_id
            ]
        )

        return asset_id, median_size, len(records)


def build_scenarios(asset_id, median_size):
    """Build controlled benchmark scenarios."""

    base_retrieval = {
        "asset_id": asset_id,
        "query": QUERY,
        "top_k": 20,
        "candidate_k": 20,
        "visual_weight": 0.5,
        "semantic_weight": 0.5,
        "rrf_k": 60,
        "exclude_self": True,
    }

    base_request = {
        "top_k": 5,
        "target_scene": "landscape",
        "context_matching_mode": "exact",
        "aesthetic_model_name": MODEL_NAME,
        "aesthetic_model_version": MODEL_VERSION,
        "missing_prediction_policy": "retrieval_only",
        "weights": {
            "retrieval": 0.60,
            "aesthetic": 0.25,
            "context": 0.15,
        },
    }

    def build(retrieval_updates=None, request_updates=None):

        retrieval = {
            **base_retrieval,
            **(retrieval_updates or {}),
        }

        request = {
            **base_request,
            **(request_updates or {}),
        }

        return RecommendationRequest(
            retrieval=retrieval,
            **request,
        )

    return {
        "text_only": build(
            {
                "asset_id": None,
                "visual_weight": 0.0,
                "semantic_weight": 1.0,
            }
        ),
        "image_only": build(
            {
                "query": None,
                "visual_weight": 1.0,
                "semantic_weight": 0.0,
            }
        ),
        "hybrid": build(),
        "hybrid_filtered": build(
            {
                "filters": {
                    "max_file_size_bytes": median_size,
                }
            }
        ),
        "hybrid_retrieval_baseline": build(
            request_updates={
                "weights": {
                    "retrieval": 1.0,
                    "aesthetic": 0.0,
                    "context": 0.0,
                },
            }
        ),
        "hybrid_confidence_weighted": build(
            request_updates={
                "context_matching_mode": ("confidence_weighted"),
            }
        ),
        "hybrid_missing_predictions": build(
            request_updates={
                "aesthetic_model_version": (UNAVAILABLE_VERSION),
            }
        ),
        "empty_filter": build(
            {
                "filters": {
                    "min_width": 100000,
                }
            }
        ),
    }


def summarize(values):
    """Calculate descriptive latency statistics."""

    data = np.asarray(values, dtype=np.float64)

    return {
        "mean": float(np.mean(data)),
        "std": float(np.std(data)),
        "median": float(np.median(data)),
        "p95": float(np.percentile(data, 95)),
        "p99": float(np.percentile(data, 99)),
        "min": float(np.min(data)),
        "max": float(np.max(data)),
    }


def ranking_signature(response):
    """Return ordered asset IDs."""

    return tuple(item.asset_id for item in response.results)


def validate_response(response, scenario):
    """Validate benchmark responses."""

    assert response.count == len(response.results)

    assert (
        response.candidates_with_predictions + response.candidates_without_predictions
        == response.candidate_count
    )

    assert response.excluded_candidates == 0

    if scenario == "empty_filter":
        assert response.count == 0
        assert response.candidate_count == 0

    else:
        assert response.count == 5

    if scenario == "hybrid_missing_predictions":
        assert response.candidates_with_predictions == 0

        assert response.candidates_without_predictions == response.candidate_count

        for item in response.results:
            assert item.effective_weights.retrieval == 1.0

    else:
        assert response.candidates_without_predictions == 0

    scores = [item.recommendation_score for item in response.results]

    assert scores == sorted(scores, reverse=True)

    for item in response.results:
        assert item.explanation

        contributions = item.contributions

        assert (
            abs(
                contributions.retrieval
                + contributions.aesthetic
                + contributions.context
                - item.recommendation_score
            )
            < 1e-8
        )


def benchmark_scenario(
    engine,
    name,
    request,
    warmup,
    repeats,
):
    """Benchmark one recommendation scenario."""

    reference_signature = None

    for _ in range(warmup):
        response = engine.recommend(request)

        validate_response(response, name)

        reference_signature = ranking_signature(response)

    external_latency = []
    internal_latency = []
    retrieval_latency = []
    metadata_latency = []
    reranking_latency = []
    memory_samples = []

    stable_rankings = 0

    for _ in range(repeats):
        start = perf_counter()

        response = engine.recommend(request)

        elapsed_ms = (perf_counter() - start) * 1000

        external_latency.append(elapsed_ms)

        internal_latency.append(response.total_latency_ms)

        retrieval_latency.append(response.retrieval_latency_ms)

        metadata_latency.append(response.metadata_latency_ms)

        reranking_latency.append(response.reranking_latency_ms)

        memory_samples.append(memory_mib())

        validate_response(response, name)

        if ranking_signature(response) == reference_signature:
            stable_rankings += 1

    total_seconds = sum(external_latency) / 1000

    return {
        "scenario": name,
        "request": request.model_dump(mode="json"),
        "measured_requests": repeats,
        "warmup_requests": warmup,
        "returned_results": response.count,
        "candidate_count": response.candidate_count,
        "external_latency_ms": summarize(external_latency),
        "internal_latency_ms": summarize(internal_latency),
        "retrieval_latency_ms": summarize(retrieval_latency),
        "metadata_latency_ms": summarize(metadata_latency),
        "reranking_latency_ms": summarize(reranking_latency),
        "sequential_requests_per_second": (repeats / total_seconds),
        "ranking_stability": (stable_rankings / repeats),
        "sampled_max_rss_mib": max(memory_samples),
        "sampled_mean_rss_mib": float(np.mean(memory_samples)),
    }


def main():
    """Run the recommendation benchmark."""

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--threads",
        type=int,
        default=4,
    )

    parser.add_argument(
        "--repeats",
        type=int,
        default=100,
    )

    parser.add_argument(
        "--warmup",
        type=int,
        default=5,
    )

    args = parser.parse_args()

    if (
        min(
            args.threads,
            args.repeats,
            args.warmup,
        )
        < 1
    ):
        parser.error("Threads, repeats and warmup must be positive.")

    torch.set_num_threads(args.threads)

    asset_id, median_size, asset_count = load_environment()

    scenarios = build_scenarios(
        asset_id,
        median_size,
    )

    print("PyTorch:", torch.__version__)
    print("CPU threads:", torch.get_num_threads())
    print("CUDA available:", torch.cuda.is_available())
    print("Indexed assets:", asset_count)
    print("Measured requests per scenario:", args.repeats)
    print("Warm-up requests per scenario:", args.warmup)

    manager = VectorStoreManager()

    results = []

    try:
        engine = RecommendationEngine(HybridSearchEngine(manager))

        memory_before = memory_mib()

        start = perf_counter()

        first_response = engine.recommend(scenarios["hybrid"])

        first_request_ms = (perf_counter() - start) * 1000

        validate_response(
            first_response,
            "hybrid",
        )

        memory_after = memory_mib()

        print(
            "\nFirst request:",
            round(first_request_ms, 4),
            "ms",
        )

        for name, request in scenarios.items():
            print(f"\nBenchmarking: {name}")

            result = benchmark_scenario(
                engine=engine,
                name=name,
                request=request,
                warmup=args.warmup,
                repeats=args.repeats,
            )

            results.append(result)

            latency = result["external_latency_ms"]

            print(f"Mean: {latency['mean']:.4f} ms")

            print(f"P95: {latency['p95']:.4f} ms")

            print(f"P99: {latency['p99']:.4f} ms")

            print(
                "Requests/s:",
                round(
                    result["sequential_requests_per_second"],
                    2,
                ),
            )

            print(
                "Ranking stability:",
                f"{result['ranking_stability']:.2%}",
            )

    finally:
        manager.close()

    report = {
        "environment": {
            "platform": platform.platform(),
            "processor": platform.processor(),
            "logical_cpu_count": psutil.cpu_count(),
            "physical_cpu_count": psutil.cpu_count(logical=False),
            "torch_version": str(torch.__version__),
            "cpu_threads": torch.get_num_threads(),
            "cuda_available": torch.cuda.is_available(),
            "asset_count": asset_count,
        },
        "first_request_latency_ms": first_request_ms,
        "rss_before_first_request_mib": memory_before,
        "rss_after_first_request_mib": memory_after,
        "scenario_count": len(results),
        "total_measured_requests": (len(results) * args.repeats),
        "total_warmup_requests": (len(results) * args.warmup),
        "results": results,
    }

    output_path = Path(f"outputs/recommendation_benchmark_threads_{args.threads}.json")

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path.write_text(
        json.dumps(
            report,
            indent=2,
            allow_nan=False,
        ),
        encoding="utf-8",
    )

    print("\n" + "=" * 100)
    print("RECOMMENDATION BENCHMARK SUMMARY")
    print("=" * 100)

    print(
        f"{'Scenario':32} "
        f"{'Mean ms':>9} "
        f"{'P95 ms':>9} "
        f"{'P99 ms':>9} "
        f"{'Req/s':>9} "
        f"{'Stable':>9}"
    )

    for result in results:
        latency = result["external_latency_ms"]

        print(
            f"{result['scenario']:32} "
            f"{latency['mean']:9.3f} "
            f"{latency['p95']:9.3f} "
            f"{latency['p99']:9.3f} "
            f"{result['sequential_requests_per_second']:9.2f} "
            f"{result['ranking_stability']:9.1%}"
        )

    print("\nMeasured requests:", report["total_measured_requests"])

    print("Report:", output_path)

    print("\nBenchmark completed successfully.")


if __name__ == "__main__":
    main()
