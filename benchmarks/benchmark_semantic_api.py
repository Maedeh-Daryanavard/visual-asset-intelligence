"""Benchmark the text-to-image retrieval REST API."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import requests

QUERIES = [
    "A beautiful mountain landscape",
    "A modern building with symmetrical architecture",
    "A photograph of flowers in nature",
    "A city street at night",
    "A photograph of an animal",
]


def summarize(values: list[float]) -> dict:
    """Calculate latency statistics."""

    return {
        "mean_ms": round(float(np.mean(values)), 3),
        "median_ms": round(float(np.median(values)), 3),
        "p95_ms": round(float(np.percentile(values, 95)), 3),
        "p99_ms": round(float(np.percentile(values, 99)), 3),
        "min_ms": round(float(np.min(values)), 3),
        "max_ms": round(float(np.max(values)), 3),
    }


def send_query(
    session: requests.Session,
    base_url: str,
    query: str,
    top_k: int,
) -> dict:
    """Send a search request and measure HTTP latency."""

    start = time.perf_counter()

    response = session.post(
        f"{base_url}/retrieval/search-by-text",
        json={
            "query": query,
            "top_k": top_k,
        },
        timeout=180,
    )

    response.raise_for_status()

    result = response.json()

    http_latency_ms = (time.perf_counter() - start) * 1000

    return {
        "query": query,
        "count": result["count"],
        "http_latency_ms": http_latency_ms,
        "encoding_latency_ms": result["encoding_latency_ms"],
        "retrieval_latency_ms": result["retrieval_latency_ms"],
        "service_latency_ms": result["total_latency_ms"],
    }


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--base-url",
        default="http://127.0.0.1:8000",
    )

    parser.add_argument(
        "--num-requests",
        type=int,
        default=50,
    )

    parser.add_argument(
        "--warmup",
        type=int,
        default=5,
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/benchmark_semantic_api.json"),
    )

    args = parser.parse_args()

    if args.num_requests < 1:
        parser.error("Number of requests must be positive.")

    if args.warmup < 0:
        parser.error("Warmup must not be negative.")

    if not 1 <= args.top_k <= 100:
        parser.error("Top-k must be between 1 and 100.")

    base_url = args.base_url.rstrip("/")

    with requests.Session() as session:
        stats_response = session.get(
            f"{base_url}/retrieval/semantic-stats",
            timeout=30,
        )

        stats_response.raise_for_status()
        stats = stats_response.json()

        if stats["indexed_assets"] == 0:
            parser.error("CLIP collection is empty.")

        print("Model:", stats["model_name"])
        print("Indexed assets:", stats["indexed_assets"])
        print("Model loaded:", stats["model_loaded"])

        cold_result = None

        if not stats["model_loaded"]:
            print("\nMeasuring cold request...")

            cold_result = send_query(
                session,
                base_url,
                QUERIES[0],
                args.top_k,
            )

        else:
            print("\nModel already loaded. Cold measurement skipped.")

        print("\nRunning warmup requests...")

        for index in range(args.warmup):
            send_query(
                session,
                base_url,
                QUERIES[index % len(QUERIES)],
                args.top_k,
            )

        measurements = []

        print("\nRunning measured requests...")

        benchmark_start = time.perf_counter()

        for index in range(args.num_requests):
            result = send_query(
                session,
                base_url,
                QUERIES[index % len(QUERIES)],
                args.top_k,
            )

            measurements.append(result)

            print(
                f"Request {index + 1}/{args.num_requests}: "
                f"{result['http_latency_ms']:.2f} ms"
            )

        elapsed_seconds = time.perf_counter() - benchmark_start

    http_values = [item["http_latency_ms"] for item in measurements]

    encoding_values = [item["encoding_latency_ms"] for item in measurements]

    retrieval_values = [item["retrieval_latency_ms"] for item in measurements]

    service_values = [item["service_latency_ms"] for item in measurements]

    overhead_values = [
        item["http_latency_ms"] - item["service_latency_ms"] for item in measurements
    ]

    summary = {
        "model_name": stats["model_name"],
        "collection": stats["collection"],
        "indexed_assets": stats["indexed_assets"],
        "embedding_dim": stats["embedding_dim"],
        "num_queries": len(QUERIES),
        "num_requests": args.num_requests,
        "warmup_requests": args.warmup,
        "top_k": args.top_k,
        "concurrency": 1,
        "cold_request": cold_result,
        "warm_requests": {
            "http_latency": summarize(http_values),
            "encoding_latency": summarize(encoding_values),
            "retrieval_latency": summarize(retrieval_values),
            "service_latency": summarize(service_values),
            "http_overhead": summarize(overhead_values),
        },
        "requests_per_second": round(
            args.num_requests / elapsed_seconds,
            3,
        ),
        "mean_result_count": round(
            float(np.mean([item["count"] for item in measurements])),
            3,
        ),
        "measurements": measurements,
    }

    args.output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    args.output.write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    print("\nBenchmark summary:")

    print(
        json.dumps(
            {key: value for key, value in summary.items() if key != "measurements"},
            indent=2,
        )
    )

    print(f"\nSaved to: {args.output}")


if __name__ == "__main__":
    main()
