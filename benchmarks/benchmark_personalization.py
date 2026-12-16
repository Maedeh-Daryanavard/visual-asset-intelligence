"""Benchmark warm standard and personalized recommendations."""

import argparse
import json
import time
from pathlib import Path
from statistics import mean

import numpy as np
import psutil
import torch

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

MODEL_VERSION = (
    "sha256-2fd39c2e131d57cea0b2b6d54a98bcc83a1c008e07229cecb609cf5e7fe2c0fe"
)

ASSET_ID = "f8c9e7a16f5f905672ea24b4f50bebeb50bc22354cf1af224037c6cbfd72cc66"

PROFILE = {
    "name": "Benchmark profile",
    "preferences": [
        {"attribute_name": "ColorHarmony"},
        {"attribute_name": "VividColor"},
        {"attribute_name": "Content"},
    ],
}


def build_requests():
    """Build matched standard and personalized workloads."""

    modalities = {
        "text": {
            "query": "A beautiful mountain landscape",
        },
        "image": {
            "asset_id": ASSET_ID,
        },
        "hybrid": {
            "asset_id": ASSET_ID,
            "query": "A beautiful mountain landscape",
        },
    }

    requests = {}

    for name, modality in modalities.items():
        base = {
            "retrieval": {
                **modality,
                "top_k": 20,
                "candidate_k": 20,
            },
            "top_k": 5,
            "target_scene": "landscape",
            "aesthetic_model_version": MODEL_VERSION,
        }

        requests[f"{name}_standard"] = RecommendationRequest.model_validate(base)

        requests[f"{name}_personalized"] = RecommendationRequest.model_validate(
            {
                **base,
                "preference_profile": PROFILE,
            }
        )

    return requests


def summarize(samples):
    """Summarize measured request latencies."""

    return {
        "mean_ms": mean(samples),
        "median_ms": float(np.median(samples)),
        "p95_ms": float(np.percentile(samples, 95)),
        "p99_ms": float(np.percentile(samples, 99)),
        "min_ms": min(samples),
        "max_ms": max(samples),
        "throughput_requests_per_second": (1000 / mean(samples)),
    }


def main():
    """Run the benchmark."""

    parser = argparse.ArgumentParser()

    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=5)

    args = parser.parse_args()

    if min(args.threads, args.repeats, args.warmup) < 1:
        parser.error("All parameters must be positive.")

    torch.set_num_threads(args.threads)

    process = psutil.Process()
    manager = VectorStoreManager()

    try:
        engine = RecommendationEngine(HybridSearchEngine(manager))

        requests = build_requests()

        samples = {
            name: {
                "latency": [],
                "metadata": [],
                "reranking": [],
            }
            for name in requests
        }

        reference_ids = {}

        for name, request in requests.items():
            for _ in range(args.warmup):
                response = engine.recommend(request)

                assert response.count == 5

            reference_ids[name] = [item.asset_id for item in response.results]

        peak_sampled_rss = process.memory_info().rss

        # Interleave workloads to reduce ordering bias.
        for repeat in range(args.repeats):
            names = list(requests)

            if repeat % 2:
                names.reverse()

            for name in names:
                start = time.perf_counter()

                response = engine.recommend(requests[name])

                elapsed = (time.perf_counter() - start) * 1000

                assert response.count == 5

                assert [item.asset_id for item in response.results] == reference_ids[
                    name
                ]

                samples[name]["latency"].append(elapsed)

                samples[name]["metadata"].append(response.metadata_latency_ms)

                samples[name]["reranking"].append(response.reranking_latency_ms)

                peak_sampled_rss = max(
                    peak_sampled_rss,
                    process.memory_info().rss,
                )

        results = {}

        for name, values in samples.items():
            results[name] = {
                **summarize(values["latency"]),
                "mean_metadata_ms": mean(values["metadata"]),
                "mean_reranking_ms": mean(values["reranking"]),
            }

        comparisons = {}

        for modality in ["text", "image", "hybrid"]:
            standard = results[f"{modality}_standard"]["mean_ms"]

            personalized = results[f"{modality}_personalized"]["mean_ms"]

            comparisons[modality] = {
                "standard_mean_ms": standard,
                "personalized_mean_ms": personalized,
                "overhead_ms": personalized - standard,
                "overhead_percent": ((personalized / standard - 1) * 100),
            }

        report = {
            "threads": args.threads,
            "repeats": args.repeats,
            "warmup_per_scenario": args.warmup,
            "measured_requests": (len(requests) * args.repeats),
            "peak_sampled_rss_mib": (peak_sampled_rss / 1024**2),
            "results": results,
            "comparisons": comparisons,
        }

        output = Path(f"outputs/personalization_benchmark_t{args.threads}.json")

        output.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        output.write_text(
            json.dumps(report, indent=2),
            encoding="utf-8",
        )

        print(json.dumps(report, indent=2))
        print(f"\nReport saved: {output}")

    finally:
        manager.close()


if __name__ == "__main__":
    main()
