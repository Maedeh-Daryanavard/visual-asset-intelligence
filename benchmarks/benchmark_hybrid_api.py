"""Benchmark hybrid retrieval API latency and ranking stability."""

import argparse
import hashlib
import json
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import requests


def summarize(values):
    """Calculate descriptive latency statistics."""
    values = np.asarray(values, dtype=float)

    return {
        "mean": float(np.mean(values)),
        "median": float(np.median(values)),
        "p95": float(np.percentile(values, 95)),
        "p99": float(np.percentile(values, 99)),
        "min": float(np.min(values)),
        "max": float(np.max(values)),
        "std": float(np.std(values)),
    }


def calculate_asset_id(path):
    digest = hashlib.sha256()

    with path.open("rb") as file:
        while chunk := file.read(8192):
            digest.update(chunk)

    return digest.hexdigest()


def send_request(
    session,
    api_url,
    payload,
    image_path=None,
):
    start = time.perf_counter()

    if image_path is None:
        response = session.post(
            f"{api_url}/retrieval/search-hybrid",
            json=payload,
            timeout=180,
        )

    else:
        form_data = {}

        for key, value in payload.items():
            if isinstance(value, (dict, bool)):
                form_data[key] = json.dumps(value)
            elif value is not None:
                form_data[key] = str(value)

        with image_path.open("rb") as image:
            response = session.post(
                f"{api_url}/retrieval/search-hybrid-by-image",
                files={
                    "file": (
                        image_path.name,
                        image,
                        "application/octet-stream",
                    )
                },
                data=form_data,
                timeout=180,
            )

    response.raise_for_status()
    result = response.json()

    http_latency = (time.perf_counter() - start) * 1000

    return result, http_latency


def extract_metrics(result, http_latency):
    service_latency = result["total_latency_ms"]

    return {
        "http_latency_ms": http_latency,
        "service_latency_ms": service_latency,
        "http_overhead_ms": http_latency - service_latency,
        "image_encoding_latency_ms": result["image_encoding_latency_ms"],
        "visual_latency_ms": result["visual_latency_ms"],
        "semantic_latency_ms": result["semantic_latency_ms"],
        "filter_latency_ms": result["filter_latency_ms"],
        "fusion_latency_ms": result["fusion_latency_ms"],
        "unique_candidates": result["unique_candidates"],
        "result_count": result["count"],
    }


def benchmark_scenario(
    session,
    api_url,
    name,
    payload,
    image_path,
    warmup,
    repetitions,
):
    print(f"\nBenchmark: {name}")

    for _ in range(warmup):
        send_request(
            session,
            api_url,
            payload,
            image_path,
        )

    observations = []
    rankings = []

    benchmark_start = time.perf_counter()

    for _ in range(repetitions):
        result, latency = send_request(
            session,
            api_url,
            payload,
            image_path,
        )

        observations.append(extract_metrics(result, latency))

        rankings.append([item["asset_id"] for item in result["results"]])

    elapsed = time.perf_counter() - benchmark_start

    statistics = {
        key: summarize([item[key] for item in observations]) for key in observations[0]
    }

    reference_ranking = rankings[0]

    exact_matches = sum(ranking == reference_ranking for ranking in rankings)

    output = {
        "scenario": name,
        "payload": payload,
        "image": (image_path.name if image_path is not None else None),
        "warmup": warmup,
        "repetitions": repetitions,
        "statistics": statistics,
        "requests_per_second": repetitions / elapsed,
        "ranking_stability": exact_matches / repetitions,
        "observations": observations,
        "reference_ranking": reference_ranking,
    }

    http = statistics["http_latency_ms"]

    print(
        f"Mean={http['mean']:.2f} ms | "
        f"P95={http['p95']:.2f} ms | "
        f"P99={http['p99']:.2f} ms | "
        f"Throughput={output['requests_per_second']:.2f} req/s"
    )

    return output


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--api-url",
        default="http://127.0.0.1:8000",
    )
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
        "--threads",
        type=int,
        required=True,
        help="CPU thread count configured on the API server.",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=5,
    )
    parser.add_argument(
        "--repetitions",
        type=int,
        default=50,
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
    )

    args = parser.parse_args()

    if args.repetitions < 1:
        parser.error("Repetitions must be positive.")

    if args.warmup < 0:
        parser.error("Warmup must be non-negative.")

    if args.threads < 1:
        parser.error("Threads must be positive.")

    for path in [
        args.indexed_image,
        args.uploaded_image,
    ]:
        if not path.is_file():
            parser.error(f"Image not found: {path}")

    asset_id = calculate_asset_id(args.indexed_image)

    query = "A beautiful mountain landscape"

    common = {
        "top_k": 5,
        "candidate_k": 20,
    }

    valid_filters = {
        "orientation": "square",
        "image_format": "JPEG",
        "min_width": 200,
        "max_width": 300,
    }

    scenarios = [
        (
            "text_only",
            {**common, "query": query},
            None,
        ),
        (
            "indexed_visual",
            {**common, "asset_id": asset_id},
            None,
        ),
        (
            "indexed_hybrid",
            {
                **common,
                "asset_id": asset_id,
                "query": query,
            },
            None,
        ),
        (
            "uploaded_visual",
            common.copy(),
            args.uploaded_image,
        ),
        (
            "uploaded_hybrid",
            {**common, "query": query},
            args.uploaded_image,
        ),
        (
            "indexed_hybrid_filtered",
            {
                **common,
                "asset_id": asset_id,
                "query": query,
                "filters": valid_filters,
            },
            None,
        ),
        (
            "uploaded_hybrid_filtered",
            {
                **common,
                "query": query,
                "filters": valid_filters,
            },
            args.uploaded_image,
        ),
        (
            "early_exit",
            {
                **common,
                "query": query,
                "filters": {"min_width": 100000},
            },
            args.uploaded_image,
        ),
    ]

    with requests.Session() as session:
        stats_response = session.get(
            f"{args.api_url}/retrieval/hybrid-stats",
            timeout=30,
        )
        stats_response.raise_for_status()

        database_stats = stats_response.json()

        # Measure the first requests before warmup.
        cold_observations = {}

        cold_requests = [
            (
                "first_text_request",
                {**common, "query": query},
                None,
            ),
            (
                "first_uploaded_visual_request",
                common.copy(),
                args.uploaded_image,
            ),
        ]

        for name, payload, image_path in cold_requests:
            result, latency = send_request(
                session,
                args.api_url,
                payload,
                image_path,
            )

            cold_observations[name] = extract_metrics(
                result,
                latency,
            )

            print(f"{name}: {latency:.2f} ms")

        results = []

        for name, payload, image_path in scenarios:
            result = benchmark_scenario(
                session=session,
                api_url=args.api_url,
                name=name,
                payload=payload,
                image_path=image_path,
                warmup=args.warmup,
                repetitions=args.repetitions,
            )

            results.append(result)

    report = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "server_threads_reported_by_operator": args.threads,
        "database_stats": database_stats,
        "cold_start_observations": cold_observations,
        "scenarios": results,
    }

    args.output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    args.output.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    print(f"\nBenchmark saved to: {args.output}")


if __name__ == "__main__":
    main()
