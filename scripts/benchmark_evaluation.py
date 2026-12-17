"""Warm, single-request latency benchmark on the isolated evaluation data."""

import argparse
import hashlib
import json
import platform
import random
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from statistics import mean
from time import perf_counter

from scripts.evaluate_comparative import (
    EVALUATION_DB,
    MODEL_NAME,
    MODEL_VERSION,
    load_predictions,
    load_references,
    verify_collections,
)
from visual_asset_intelligence.evaluation.comparative import (
    CANDIDATE_K,
    RRF_K,
    WEIGHTS,
    validate_ranking,
)

METHODS = ("M1", "M2", "M3", "M4", "M5", "M6")
TOP_K = 5
PROFILE = "color-high"


def select_queries(queries):
    """Choose one deterministic hybrid query from each scene."""
    groups = defaultdict(list)
    for query in queries:
        if query["modality"] == "hybrid":
            groups[query["target_scene"]].append(query)
    if len(groups) != 10 or any(len(group) != 3 for group in groups.values()):
        raise ValueError("Expected 10 scenes with three hybrid queries each")
    return [
        min(queries, key=lambda query: query["query_id"])
        for _, queries in sorted(groups.items())
    ]


def expected_ranking_index(report):
    result = {}
    for entry in report["query_rankings"]:
        if entry["modality"] != "hybrid":
            continue
        for ranking in entry["rankings"]:
            method = ranking["method"]
            profile = ranking["profile"]
            if method in METHODS and profile == (PROFILE if method == "M6" else ""):
                key = (entry["query_id"], method)
                if key in result:
                    raise ValueError(f"Duplicate stored ranking: {key}")
                result[key] = ranking["asset_ids"][:TOP_K]
    return result


def make_engines(manager):
    from visual_asset_intelligence.recommendation.engine import RecommendationEngine
    from visual_asset_intelligence.retrieval.hybrid_search import HybridSearchEngine

    class EvaluationHybridEngine(HybridSearchEngine):
        """Apply verified corpus eligibility without changing production filters."""

        allowed_asset_ids = None

        def _resolve_metadata_filters(self, filters):
            if filters is not None and filters.is_active():
                raise ValueError("Unexpected additional metadata filter")
            if self.allowed_asset_ids is None:
                raise RuntimeError("Missing benchmark eligibility")
            return self.allowed_asset_ids, 0.0

    hybrid = EvaluationHybridEngine(manager)
    return hybrid, RecommendationEngine(hybrid)


def run_request(method, manager, hybrid, recommender, query, allowed, profile):
    """Execute a single real retrieval or recommendation request."""
    from visual_asset_intelligence.database.qdrant_store import DEFAULT_MODEL
    from visual_asset_intelligence.schemas.hybrid_search import HybridSearchRequest
    from visual_asset_intelligence.schemas.recommendation import RecommendationRequest
    from visual_asset_intelligence.schemas.semantic_search import TextSearchRequest

    start = perf_counter()
    if method == "M1":
        response = hybrid.visual_engine.search_vector(
            vector=manager.dinov2_store.get_vector(query["asset_id"]),
            top_k=CANDIDATE_K,
            model_name=DEFAULT_MODEL,
            allowed_asset_ids=allowed,
            exclude_asset_id=query["asset_id"],
        )
    elif method == "M2":
        response = hybrid.semantic_engine.search(
            TextSearchRequest(query=query["query_text"], top_k=CANDIDATE_K),
            allowed_asset_ids=allowed,
            exclude_asset_id=query["asset_id"],
        )
    else:
        hybrid.allowed_asset_ids = allowed
        retrieval = {
            "asset_id": query["asset_id"],
            "query": query["query_text"],
            "top_k": CANDIDATE_K,
            "candidate_k": CANDIDATE_K,
            "visual_weight": 0.5,
            "semantic_weight": 0.5,
            "rrf_k": RRF_K,
            "exclude_self": True,
        }
        if method == "M3":
            response = hybrid.search(HybridSearchRequest.model_validate(retrieval))
        else:
            request = RecommendationRequest.model_validate(
                {
                    "retrieval": retrieval,
                    "top_k": TOP_K,
                    "target_scene": query["target_scene"],
                    "context_matching_mode": "exact",
                    "aesthetic_model_name": MODEL_NAME,
                    "aesthetic_model_version": MODEL_VERSION,
                    "weights": dict(
                        zip(
                            ("retrieval", "aesthetic", "context", "preference"),
                            WEIGHTS[method],
                            strict=True,
                        )
                    ),
                    "missing_prediction_policy": "exclude",
                    "preference_missing_policy": "strict",
                    "preference_profile": profile if method == "M6" else None,
                }
            )
            response = recommender.recommend(request)
    ids = [item.asset_id for item in response.results[:TOP_K]]
    duration = (perf_counter() - start) * 1000.0

    if method in {"M1", "M2", "M3"} and len(response.results) != CANDIDATE_K:
        raise ValueError("Incomplete retrieval candidate pool")
    if method in {"M4", "M5", "M6"} and (
        response.candidate_count != CANDIDATE_K
        or response.candidates_without_predictions != 0
        or response.excluded_candidates != 0
        or len(response.results) != TOP_K
    ):
        raise ValueError("Unexpected recommendation candidate coverage")
    validate_ranking(ids, set(allowed), TOP_K)

    stages = {}
    for name in (
        "encoding_latency_ms",
        "retrieval_latency_ms",
        "visual_latency_ms",
        "semantic_latency_ms",
        "fusion_latency_ms",
        "metadata_latency_ms",
        "reranking_latency_ms",
        "total_latency_ms",
    ):
        value = getattr(response, name, None)
        if value is not None:
            stages[name] = float(value)
    return ids, duration, stages


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--benchmark", type=Path, required=True)
    parser.add_argument("--relevance", type=Path, required=True)
    parser.add_argument("--profiles", type=Path, required=True)
    parser.add_argument("--storage", type=Path, required=True)
    parser.add_argument("--comparison", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.repeats < 1 or args.threads < 1:
        parser.error("--threads and --repeats must be positive")

    import psutil
    import torch
    from qdrant_client import QdrantClient

    from visual_asset_intelligence.database.vector_store_manager import (
        VectorStoreManager,
    )
    from visual_asset_intelligence.evaluation.performance_metrics import (
        calculate_performance_metrics,
    )

    torch.set_num_threads(args.threads)
    dataset, queries, judgments, profiles, provenance = load_references(args)
    load_predictions(dataset)  # preflight only; actual requests read PostgreSQL again
    comparison_bytes = args.comparison.read_bytes()
    comparison = json.loads(comparison_bytes)
    if comparison["status"] != "passed" or comparison["provenance"] != provenance:
        raise ValueError("Comparison report provenance mismatch")
    expected = expected_ranking_index(comparison)
    selected = select_queries(queries)
    if not args.storage.is_dir():
        raise ValueError("Missing evaluation vector storage")
    for query in selected:
        for method in METHODS:
            if (query["query_id"], method) not in expected:
                raise ValueError("Missing reference ranking")

    process = psutil.Process()
    rng = random.Random(args.seed)
    measurements = []
    allowed_by_query = {
        query["query_id"]: sorted(judgments[query["query_id"]]["relevance"])
        for query in selected
    }
    client = QdrantClient(path=str(args.storage))
    manager = None
    try:
        verify_collections(client, dataset)
        manager = VectorStoreManager(client=client)
        hybrid, recommender = make_engines(manager)
        print("Warming up six retrieval/recommendation methods...")
        for method in METHODS:
            query = selected[0]
            run_request(
                method,
                manager,
                hybrid,
                recommender,
                query,
                allowed_by_query[query["query_id"]],
                profiles[PROFILE],
            )
        rss_baseline = process.memory_info().rss / 1024**2
        print("Warm-up completed. Starting measured requests.")
        for repeat in range(1, args.repeats + 1):
            order = list(selected)
            rng.shuffle(order)
            for query in order:
                methods = list(METHODS)
                rng.shuffle(methods)
                for method in methods:
                    key = (query["query_id"], method)
                    ids, latency, stages = run_request(
                        method,
                        manager,
                        hybrid,
                        recommender,
                        query,
                        allowed_by_query[query["query_id"]],
                        profiles[PROFILE],
                    )
                    measurements.append(
                        {
                            "repeat": repeat,
                            "query_id": query["query_id"],
                            "scene": query["target_scene"],
                            "method": method,
                            "latency_ms": latency,
                            "stages_ms": stages,
                            "ranking_matches": ids == expected[key],
                            "rss_after_mb": process.memory_info().rss / 1024**2,
                        }
                    )
            print(f"Repeat {repeat}/{args.repeats} completed")
    finally:
        if manager is not None:
            manager.close()
        client.close()

    summary = {}
    for method in METHODS:
        rows = [row for row in measurements if row["method"] == method]
        latencies = [row["latency_ms"] for row in rows]
        metrics = asdict(
            calculate_performance_metrics(
                latencies, elapsed_seconds=sum(latencies) / 1000.0
            )
        )
        stage_names = sorted({name for row in rows for name in row["stages_ms"]})
        summary[method] = {
            **metrics,
            "ranking_match_count": sum(row["ranking_matches"] for row in rows),
            "mean_stages_ms": {
                name: mean(
                    row["stages_ms"][name] for row in rows if name in row["stages_ms"]
                )
                for name in stage_names
            },
            "max_observed_rss_after_mb": max(row["rss_after_mb"] for row in rows),
        }
    matches = all(row["ranking_matches"] for row in measurements)
    report = {
        "status": "passed" if matches else "ranking_mismatch",
        "database": EVALUATION_DB,
        "provenance": provenance,
        "comparison_sha256": hashlib.sha256(comparison_bytes).hexdigest(),
        "scope": "warm_serial_request_stream_in_process",
        "candidate_k": CANDIDATE_K,
        "top_k": TOP_K,
        "profile_for_M6": PROFILE,
        "seed": args.seed,
        "measured_queries": [query["query_id"] for query in selected],
        "repeats": args.repeats,
        "torch_threads": torch.get_num_threads(),
        "environment": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "logical_cpus": psutil.cpu_count(),
            "cuda_available": torch.cuda.is_available(),
        },
        "rss_after_warmup_mb": rss_baseline,
        "limitations": [
            "No HTTP, concurrent workload, or cold-start latency measured.",
            "Throughput is reciprocal mean service time, not server capacity.",
            "RSS samples are process-wide post-request observations, not peak memory.",
            "Indexed image embeddings and predictions already exist.",
            "M6 uses one fixed synthetic profile.",
        ],
        "summary": summary,
        "measurements": measurements,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, allow_nan=False), encoding="utf-8"
    )
    print("\nWARM REQUEST BENCHMARK")
    for method, row in summary.items():
        print(
            f"{method}: mean={row['mean_ms']:.2f} ms "
            f"p50={row['median_ms']:.2f} ms p95={row['p95_ms']:.2f} ms "
            f"serial_rps={row['throughput_rps']:.2f} "
            f"rankings={row['ranking_match_count']}/{row['request_count']}"
        )
    print(f"Report: {args.output}")
    if not matches:
        raise RuntimeError("Rankings differed; inspect the saved report")
    print("PERFORMANCE BENCHMARK COMPLETED")


if __name__ == "__main__":
    main()
