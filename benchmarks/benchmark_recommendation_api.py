"""Benchmark recommendation REST API performance."""

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import dataclass
from math import isclose, isfinite
from pathlib import Path
from threading import Barrier
from time import perf_counter
from typing import Any

import numpy as np
import requests
from pydantic import ValidationError

from benchmarks.benchmark_preflight import (
    PreflightError,
    fetch_json,
    run_preflight,
    validate_dataset_statistics,
    validate_server_process,
)
from benchmarks.benchmark_reporting import (
    build_report,
    print_final_summary,
    save_report,
)
from benchmarks.resource_monitor import ResourceMonitor
from visual_asset_intelligence.schemas.recommendation import (
    RecommendationResponse,
)
from visual_asset_intelligence.schemas.recommendation_system import (
    RecommendationConfigResponse,
    RecommendationStatsResponse,
)

DEFAULT_BASE_URL = "http://127.0.0.1:8000"

QUERY_ASSET_ID = "f8c9e7a16f5f905672ea24b4f50bebeb50bc22354cf1af224037c6cbfd72cc66"

QUERY_TEXT = "A beautiful mountain landscape"

MODEL_NAME = "scene-aware-vit"

UNAVAILABLE_MODEL_VERSION = "benchmark-unavailable-model-version"

RECOMMENDATION_ENDPOINT = "/recommendation/recommend"

STATS_ENDPOINT = "/recommendation/stats"

CONFIG_ENDPOINT = "/recommendation/config"

DEFAULT_WARMUP = 10
DEFAULT_REPEATS = 100
DEFAULT_TIMEOUT = 120.0

DEFAULT_CONCURRENT_CLIENTS = (1, 2, 4, 8, 16)

DEFAULT_SAMPLING_INTERVAL = 0.1

DEFAULT_OUTPUT_PATH = "outputs/recommendation_api_benchmark.json"

SUPPORTED_BENCHMARK_MODES = (
    "sequential",
    "concurrent",
    "both",
)

SUPPORTED_SCENARIOS = (
    "image_only",
    "text_only",
    "hybrid",
    "hybrid_filtered",
    "hybrid_retrieval_baseline",
    "hybrid_confidence_weighted",
    "hybrid_missing_predictions",
    "empty_filter",
    "statistics",
    "configuration",
)


@dataclass(frozen=True)
class BenchmarkScenario:
    """Describe one controlled HTTP benchmark scenario."""

    name: str
    method: str
    path: str
    payload: dict[str, Any] | None = None
    expected_count: int | None = None
    expected_candidate_count: int | None = None


@dataclass(frozen=True)
class HTTPObservation:
    """Store the outcome of one measured HTTP request."""

    scenario: str
    status_code: int | None
    http_latency_ms: float
    success: bool
    response: dict[str, Any] | None = None
    error: str | None = None


@dataclass(frozen=True)
class ValidationResult:
    """Store the correctness assessment of an HTTP response."""

    valid: bool
    errors: tuple[str, ...] = ()
    ranking_signature: tuple[str, ...] | None = None


def build_base_payload(
    asset_id: str,
    model_version: str,
) -> dict[str, Any]:
    """Build the common hybrid recommendation payload."""

    return {
        "retrieval": {
            "asset_id": asset_id,
            "query": QUERY_TEXT,
            "top_k": 20,
            "candidate_k": 20,
            "visual_weight": 0.5,
            "semantic_weight": 0.5,
            "rrf_k": 60,
            "exclude_self": True,
        },
        "top_k": 5,
        "target_scene": "landscape",
        "context_matching_mode": "exact",
        "aesthetic_model_name": MODEL_NAME,
        "aesthetic_model_version": model_version,
        "missing_prediction_policy": "retrieval_only",
        "weights": {
            "retrieval": 0.60,
            "aesthetic": 0.25,
            "context": 0.15,
        },
    }


def build_scenarios(
    asset_id: str,
    model_version: str,
    median_file_size: int,
) -> dict[str, BenchmarkScenario]:
    """Build independent and reproducible benchmark scenarios."""

    if median_file_size < 1:
        raise ValueError("Median file size must be positive.")

    base = build_base_payload(
        asset_id=asset_id,
        model_version=model_version,
    )

    def recommend(
        name,
        retrieval_updates=None,
        request_updates=None,
        expected_count=5,
        expected_candidate_count=19,
    ):
        payload = deepcopy(base)

        payload["retrieval"].update(retrieval_updates or {})

        payload.update(request_updates or {})

        return BenchmarkScenario(
            name=name,
            method="POST",
            path=RECOMMENDATION_ENDPOINT,
            payload=payload,
            expected_count=expected_count,
            expected_candidate_count=expected_candidate_count,
        )

    return {
        "image_only": recommend(
            name="image_only",
            retrieval_updates={
                "query": None,
                "visual_weight": 1.0,
                "semantic_weight": 0.0,
            },
        ),
        "text_only": recommend(
            name="text_only",
            retrieval_updates={
                "asset_id": None,
                "visual_weight": 0.0,
                "semantic_weight": 1.0,
            },
            expected_candidate_count=20,
        ),
        "hybrid": recommend(
            name="hybrid",
        ),
        "hybrid_filtered": recommend(
            name="hybrid_filtered",
            retrieval_updates={
                "filters": {
                    "max_file_size_bytes": median_file_size,
                },
            },
            expected_candidate_count=10,
        ),
        "hybrid_retrieval_baseline": recommend(
            name="hybrid_retrieval_baseline",
            request_updates={
                "weights": {
                    "retrieval": 1.0,
                    "aesthetic": 0.0,
                    "context": 0.0,
                },
            },
        ),
        "hybrid_confidence_weighted": recommend(
            name="hybrid_confidence_weighted",
            request_updates={
                "context_matching_mode": ("confidence_weighted"),
            },
        ),
        "hybrid_missing_predictions": recommend(
            name="hybrid_missing_predictions",
            request_updates={
                "aesthetic_model_version": (UNAVAILABLE_MODEL_VERSION),
            },
        ),
        "empty_filter": recommend(
            name="empty_filter",
            retrieval_updates={
                "filters": {
                    "min_width": 100000,
                },
            },
            expected_count=0,
            expected_candidate_count=0,
        ),
        "statistics": BenchmarkScenario(
            name="statistics",
            method="GET",
            path=STATS_ENDPOINT,
        ),
        "configuration": BenchmarkScenario(
            name="configuration",
            method="GET",
            path=CONFIG_ENDPOINT,
        ),
    }


def resolve_model_version(
    statistics: dict[str, Any],
) -> str:
    """Resolve the unique available aesthetic model version."""

    models = [
        model
        for model in statistics["available_aesthetic_models"]
        if model["model_name"] == MODEL_NAME
    ]

    if len(models) != 1:
        raise ValueError(
            "Expected exactly one available version "
            f"of {MODEL_NAME}; found {len(models)}."
        )

    return models[0]["model_version"]


def send_request(
    session: requests.Session,
    base_url: str,
    scenario: BenchmarkScenario,
    timeout: float = 120.0,
) -> HTTPObservation:
    """Execute and measure one HTTP benchmark request."""

    if timeout <= 0:
        raise ValueError("Timeout must be positive.")

    url = f"{base_url.rstrip('/')}{scenario.path}"

    status_code = None
    started = perf_counter()

    try:
        response = session.request(
            method=scenario.method,
            url=url,
            json=scenario.payload,
            timeout=timeout,
        )

        status_code = response.status_code

        data = response.json()

        elapsed_ms = (perf_counter() - started) * 1000.0

        if status_code != 200:
            return HTTPObservation(
                scenario=scenario.name,
                status_code=status_code,
                http_latency_ms=elapsed_ms,
                success=False,
                error=f"Unexpected HTTP status: {status_code}",
            )

        if not isinstance(data, dict):
            return HTTPObservation(
                scenario=scenario.name,
                status_code=status_code,
                http_latency_ms=elapsed_ms,
                success=False,
                error="Expected a JSON object.",
            )

        return HTTPObservation(
            scenario=scenario.name,
            status_code=status_code,
            http_latency_ms=elapsed_ms,
            success=True,
            response=data,
        )

    except (requests.RequestException, ValueError) as exc:
        elapsed_ms = (perf_counter() - started) * 1000.0

        return HTTPObservation(
            scenario=scenario.name,
            status_code=status_code,
            http_latency_ms=elapsed_ms,
            success=False,
            error=f"{type(exc).__name__}: {exc}",
        )


def extract_metrics(
    observation: HTTPObservation,
) -> dict[str, Any]:
    """Extract HTTP and internal service timing metrics."""

    metrics = {
        "scenario": observation.scenario,
        "success": observation.success,
        "status_code": observation.status_code,
        "http_latency_ms": observation.http_latency_ms,
        "error": observation.error,
        "engine_latency_ms": None,
        "http_overhead_ms": None,
        "retrieval_latency_ms": None,
        "metadata_latency_ms": None,
        "reranking_latency_ms": None,
        "candidate_count": None,
        "result_count": None,
    }

    if not observation.success:
        return metrics

    data = observation.response

    if data is None:
        return metrics

    engine_latency = data.get("total_latency_ms")

    if engine_latency is not None:
        metrics["engine_latency_ms"] = engine_latency

        metrics["http_overhead_ms"] = observation.http_latency_ms - engine_latency

    metrics["retrieval_latency_ms"] = data.get("retrieval_latency_ms")

    metrics["metadata_latency_ms"] = data.get("metadata_latency_ms")

    metrics["reranking_latency_ms"] = data.get("reranking_latency_ms")

    metrics["candidate_count"] = data.get("candidate_count")

    metrics["result_count"] = data.get("count")

    return metrics


def summarize(
    values: list[float],
) -> dict[str, float] | None:
    """Calculate descriptive statistics for measured values."""

    if not values:
        return None

    data = np.asarray(
        values,
        dtype=np.float64,
    )

    if not np.all(np.isfinite(data)):
        raise ValueError("Measurements must contain finite values.")

    return {
        "mean": float(np.mean(data)),
        "std": float(np.std(data)),
        "median": float(np.median(data)),
        "p95": float(np.percentile(data, 95)),
        "p99": float(np.percentile(data, 99)),
        "min": float(np.min(data)),
        "max": float(np.max(data)),
    }


def validate_recommendation_response(
    data: dict[str, Any],
    scenario: BenchmarkScenario,
) -> ValidationResult:
    """Validate recommendation schema and ranking invariants."""

    errors = []

    try:
        response = RecommendationResponse.model_validate(data)

    except ValidationError as exc:
        return ValidationResult(
            valid=False,
            errors=(f"Response schema validation failed: {exc}",),
        )

    payload = scenario.payload or {}

    if response.count != len(response.results):
        errors.append("Result count mismatch.")

    if (
        scenario.expected_count is not None
        and response.count != scenario.expected_count
    ):
        errors.append(
            f"Expected {scenario.expected_count} results, received {response.count}."
        )

    if (
        scenario.expected_candidate_count is not None
        and response.candidate_count != scenario.expected_candidate_count
    ):
        errors.append("Unexpected candidate count.")

    if (
        response.candidates_with_predictions + response.candidates_without_predictions
        != response.candidate_count
    ):
        errors.append("Candidate coverage mismatch.")

    if response.excluded_candidates != 0:
        errors.append("Unexpected excluded candidates.")

    if response.count > response.candidate_count:
        errors.append("Result count exceeds candidate count.")

    if response.context_matching_mode != payload.get("context_matching_mode"):
        errors.append("Context matching mode mismatch.")

    if response.aesthetic_model_version != payload.get("aesthetic_model_version"):
        errors.append("Aesthetic model version mismatch.")

    if response.aesthetic_model_name != payload.get("aesthetic_model_name"):
        errors.append("Aesthetic model name mismatch.")

    if response.target_scene != payload.get("target_scene"):
        errors.append("Target scene mismatch.")

    if response.missing_prediction_policy != payload.get("missing_prediction_policy"):
        errors.append("Missing prediction policy mismatch.")

    asset_ids = tuple(item.asset_id for item in response.results)

    if len(asset_ids) != len(set(asset_ids)):
        errors.append("Duplicate asset IDs.")

    scores = [item.recommendation_score for item in response.results]

    if scores != sorted(scores, reverse=True):
        errors.append("Results are not sorted by score.")

    retrieval = payload.get("retrieval", {})

    query_asset_id = retrieval.get("asset_id")

    if (
        retrieval.get("exclude_self")
        and query_asset_id is not None
        and query_asset_id in asset_ids
    ):
        errors.append("Query asset was not excluded.")

    for expected_rank, item in enumerate(
        response.results,
        start=1,
    ):
        if item.rank != expected_rank:
            errors.append(f"Invalid rank for {item.asset_id}.")

        if not item.explanation:
            errors.append(f"Missing explanation for {item.asset_id}.")

        contributions = item.contributions

        total_contribution = (
            contributions.retrieval + contributions.aesthetic + contributions.context
        )

        if not isclose(
            total_contribution,
            item.recommendation_score,
            rel_tol=0.0,
            abs_tol=1e-8,
        ):
            errors.append(f"Contribution mismatch for {item.asset_id}.")

        weights = item.effective_weights

        weight_sum = weights.retrieval + weights.aesthetic + weights.context

        if not isclose(
            weight_sum,
            1.0,
            rel_tol=0.0,
            abs_tol=1e-8,
        ):
            errors.append(f"Invalid effective weights for {item.asset_id}.")

    if scenario.name == "hybrid_missing_predictions":
        if response.candidates_with_predictions != 0:
            errors.append("Unexpected available predictions.")

        if response.candidates_without_predictions != response.candidate_count:
            errors.append("Missing prediction count mismatch.")

        for item in response.results:
            if item.aesthetic_prediction_available:
                errors.append("Unexpected aesthetic prediction.")

            if item.effective_weights.retrieval != 1.0:
                errors.append("Invalid retrieval-only fallback.")

    else:
        if response.candidates_without_predictions != 0:
            errors.append("Unexpected missing predictions.")

        for item in response.results:
            if not item.aesthetic_prediction_available:
                errors.append("Expected an aesthetic prediction.")

    timing_fields = (
        "total_latency_ms",
        "retrieval_latency_ms",
        "metadata_latency_ms",
        "reranking_latency_ms",
    )

    for field in timing_fields:
        value = getattr(response, field)

        if not isfinite(value) or value < 0:
            errors.append(f"Invalid timing metric: {field}.")

    return ValidationResult(
        valid=not errors,
        errors=tuple(errors),
        ranking_signature=asset_ids,
    )


def validate_statistics_response(
    data: dict[str, Any],
) -> ValidationResult:
    """Validate resource statistics for the benchmark dataset."""

    try:
        response = RecommendationStatsResponse.model_validate(data)

    except ValidationError as exc:
        return ValidationResult(
            valid=False,
            errors=(f"Statistics schema validation failed: {exc}",),
        )

    errors = []

    expected = {
        "total_assets": 20,
        "dinov2_vectors": 20,
        "clip_vectors": 20,
        "aesthetic_predictions": 20,
        "predicted_assets": 20,
        "attribute_predictions": 220,
        "aesthetic_coverage_percent": 100.0,
    }

    for field, expected_value in expected.items():
        actual_value = getattr(response, field)

        if actual_value != expected_value:
            errors.append(
                f"{field}: expected {expected_value}, received {actual_value}."
            )

    try:
        resolve_model_version(data)

    except ValueError as exc:
        errors.append(str(exc))

    return ValidationResult(
        valid=not errors,
        errors=tuple(errors),
    )


def validate_configuration_response(
    data: dict[str, Any],
) -> ValidationResult:
    """Validate recommendation configuration."""

    try:
        response = RecommendationConfigResponse.model_validate(data)

    except ValidationError as exc:
        return ValidationResult(
            valid=False,
            errors=(f"Configuration schema validation failed: {exc}",),
        )

    errors = []

    if response.default_top_k != 5:
        errors.append("Unexpected default top_k.")

    if response.default_candidate_k != 20:
        errors.append("Unexpected default candidate_k.")

    if response.default_rrf_k != 60:
        errors.append("Unexpected default RRF constant.")

    if len(response.supported_scenes) != 10:
        errors.append("Unexpected number of supported scenes.")

    if response.online_aesthetic_inference:
        errors.append("Online aesthetic inference must be disabled.")

    if not response.metadata_filtering_supported:
        errors.append("Metadata filtering is unavailable.")

    if not response.ranking_explanations_supported:
        errors.append("Ranking explanations are unavailable.")

    if set(response.supported_query_modes) != {
        "text",
        "indexed_image",
        "hybrid",
    }:
        errors.append("Unexpected supported query modes.")

    return ValidationResult(
        valid=not errors,
        errors=tuple(errors),
    )


def validate_observation(
    observation: HTTPObservation,
    scenario: BenchmarkScenario,
) -> ValidationResult:
    """Validate a measured HTTP response."""

    if observation.scenario != scenario.name:
        return ValidationResult(
            valid=False,
            errors=("Scenario name mismatch.",),
        )

    if not observation.success:
        return ValidationResult(
            valid=False,
            errors=(observation.error or "HTTP request failed.",),
        )

    if observation.status_code != 200:
        return ValidationResult(
            valid=False,
            errors=("Unexpected HTTP status.",),
        )

    if not isfinite(observation.http_latency_ms) or observation.http_latency_ms < 0:
        return ValidationResult(
            valid=False,
            errors=("Invalid HTTP latency.",),
        )

    if observation.response is None:
        return ValidationResult(
            valid=False,
            errors=("Missing response body.",),
        )

    if scenario.path == RECOMMENDATION_ENDPOINT:
        return validate_recommendation_response(
            observation.response,
            scenario,
        )

    if scenario.path == STATS_ENDPOINT:
        return validate_statistics_response(
            observation.response,
        )

    if scenario.path == CONFIG_ENDPOINT:
        return validate_configuration_response(
            observation.response,
        )

    return ValidationResult(
        valid=False,
        errors=("Unsupported benchmark endpoint.",),
    )


def build_observation_record(
    observation: HTTPObservation,
    validation: ValidationResult,
) -> dict[str, Any]:
    """Combine HTTP measurements and correctness results."""

    metrics = extract_metrics(observation)

    metrics["http_success"] = observation.success
    metrics["validation_success"] = validation.valid

    metrics["success"] = observation.success and validation.valid

    metrics["validation_errors"] = list(validation.errors)

    metrics["ranking_signature"] = (
        list(validation.ranking_signature)
        if validation.ranking_signature is not None
        else None
    )

    return metrics


def aggregate_observations(
    observations: list[dict[str, Any]],
    elapsed_seconds: float,
    reference_ranking: tuple[str, ...] | None = None,
) -> dict[str, Any]:
    """Aggregate performance and correctness statistics."""

    if not observations:
        raise ValueError("No measured observations.")

    if not isfinite(elapsed_seconds) or elapsed_seconds <= 0:
        raise ValueError("Elapsed time must be finite and positive.")

    total = len(observations)

    successful = [item for item in observations if item["success"]]

    failed = [item for item in observations if not item["success"]]

    http_failures = sum(not item["http_success"] for item in observations)

    validation_failures = sum(
        item["http_success"] and not item["validation_success"] for item in observations
    )

    metric_fields = (
        "http_latency_ms",
        "engine_latency_ms",
        "http_overhead_ms",
        "retrieval_latency_ms",
        "metadata_latency_ms",
        "reranking_latency_ms",
    )

    statistics = {}

    for field in metric_fields:
        values = [item[field] for item in successful if item[field] is not None]

        statistics[field] = summarize(values)

    failed_latency = summarize([item["http_latency_ms"] for item in failed])

    ranking_stability = None
    stable_rankings = None
    ranking_observations = 0

    if reference_ranking is not None:
        rankings = [
            tuple(item["ranking_signature"])
            for item in successful
            if item["ranking_signature"] is not None
        ]

        ranking_observations = len(rankings)

        stable_rankings = sum(ranking == reference_ranking for ranking in rankings)

        if rankings:
            ranking_stability = stable_rankings / len(rankings)

    return {
        "measured_requests": total,
        "successful_requests": len(successful),
        "failed_requests": len(failed),
        "http_failures": http_failures,
        "validation_failures": validation_failures,
        "success_rate": len(successful) / total,
        "error_rate": len(failed) / total,
        "elapsed_seconds": elapsed_seconds,
        "requests_per_second": (total / elapsed_seconds),
        "successful_requests_per_second": (len(successful) / elapsed_seconds),
        "ranking_stability": ranking_stability,
        "stable_rankings": stable_rankings,
        "ranking_observations": ranking_observations,
        "statistics": statistics,
        "failed_request_latency_ms": failed_latency,
    }


def benchmark_sequential(
    session: requests.Session,
    base_url: str,
    scenario: BenchmarkScenario,
    warmup: int = 10,
    repeats: int = 100,
    timeout: float = 120.0,
    server_pid: int | None = None,
    sampling_interval: float = 0.1,
) -> dict[str, Any]:
    """Benchmark one scenario using sequential HTTP requests."""

    if warmup < 1:
        raise ValueError("Warm-up requests must be positive.")

    if repeats < 1:
        raise ValueError("Measured requests must be positive.")

    reference_ranking = None

    print(f"\nBenchmarking: {scenario.name}")

    # Warm-up phase.
    for index in range(warmup):
        observation = send_request(
            session=session,
            base_url=base_url,
            scenario=scenario,
            timeout=timeout,
        )

        validation = validate_observation(
            observation,
            scenario,
        )

        if not validation.valid:
            raise RuntimeError(
                f"Warm-up failed for {scenario.name}: {validation.errors}"
            )

        if index == 0:
            reference_ranking = validation.ranking_signature

        elif validation.ranking_signature != reference_ranking:
            raise RuntimeError(f"Unstable warm-up ranking: {scenario.name}")

    # Measured phase.
    observations = []

    monitor = (
        ResourceMonitor(
            pid=server_pid,
            interval=sampling_interval,
        )
        if server_pid is not None
        else None
    )

    with monitor if monitor is not None else nullcontext():
        started = perf_counter()

        for _ in range(repeats):
            observation = send_request(
                session=session,
                base_url=base_url,
                scenario=scenario,
                timeout=timeout,
            )

            validation = validate_observation(
                observation,
                scenario,
            )

            record = build_observation_record(
                observation,
                validation,
            )

            observations.append(record)

        elapsed_seconds = perf_counter() - started

    resource_usage = monitor.summary() if monitor is not None else None

    summary = aggregate_observations(
        observations=observations,
        elapsed_seconds=elapsed_seconds,
        reference_ranking=reference_ranking,
    )

    return {
        "scenario": scenario.name,
        "mode": "sequential",
        "method": scenario.method,
        "path": scenario.path,
        "payload": scenario.payload,
        "warmup_requests": warmup,
        "concurrent_clients": 1,
        "reference_ranking": (
            list(reference_ranking) if reference_ranking is not None else None
        ),
        **summary,
        "observations": observations,
        "resource_usage": resource_usage,
    }


def print_benchmark_summary(
    result: dict[str, Any],
) -> None:
    """Print a concise benchmark summary."""

    latency = result["statistics"]["http_latency_ms"]

    print(f"\nScenario: {result['scenario']}")

    print(
        "Successful requests:",
        result["successful_requests"],
        "/",
        result["measured_requests"],
    )

    print(
        "Error rate:",
        f"{result['error_rate']:.2%}",
    )

    if latency is not None:
        print(
            "Mean latency:",
            f"{latency['mean']:.3f} ms",
        )

        print(
            "P50 latency:",
            f"{latency['median']:.3f} ms",
        )

        print(
            "P95 latency:",
            f"{latency['p95']:.3f} ms",
        )

        print(
            "P99 latency:",
            f"{latency['p99']:.3f} ms",
        )

    else:
        print("No successful latency measurements.")

    print(
        "Throughput:",
        f"{result['requests_per_second']:.2f} req/s",
    )

    print(
        "Successful throughput:",
        f"{result['successful_requests_per_second']:.2f} req/s",
    )

    stability = result["ranking_stability"]

    if stability is None:
        print("Ranking stability: N/A")
    else:
        print(
            "Ranking stability:",
            f"{stability:.2%}",
        )

    resources = result.get("resource_usage")

    if resources is not None:
        print(
            "Resource monitoring:",
            "PASSED" if resources["monitoring_success"] else "FAILED",
        )

        print(
            "Resource samples:",
            resources["sample_count"],
        )

        cpu = resources["mean_normalized_cpu_percent"]

        if cpu is not None:
            print(
                "Mean normalized CPU:",
                f"{cpu:.2f}%",
            )

        print(
            "Maximum sampled RSS:",
            f"{resources['max_sampled_rss_mib']:.2f} MiB",
        )

        growth = resources["rss_growth_mib"]

        if growth is not None:
            print(
                "RSS growth:",
                f"{growth:+.2f} MiB",
            )


def distribute_requests(
    total_requests: int,
    concurrent_clients: int,
) -> list[int]:
    """Distribute requests evenly across concurrent clients."""

    if total_requests < 1:
        raise ValueError("Total requests must be positive.")

    if concurrent_clients < 1:
        raise ValueError("Concurrent clients must be positive.")

    if concurrent_clients > total_requests:
        raise ValueError("Concurrent clients cannot exceed total requests.")

    quotient, remainder = divmod(
        total_requests,
        concurrent_clients,
    )

    return [quotient + int(index < remainder) for index in range(concurrent_clients)]


def benchmark_concurrent(
    base_url: str,
    scenario: BenchmarkScenario,
    concurrent_clients: int = 4,
    warmup: int = 3,
    repeats: int = 200,
    timeout: float = 120.0,
    server_pid: int | None = None,
    sampling_interval: float = 0.1,
) -> dict[str, Any]:
    """Benchmark a scenario with concurrent HTTP clients."""

    if warmup < 1:
        raise ValueError("Warm-up requests must be positive.")

    if not isfinite(timeout) or timeout <= 0:
        raise ValueError("Timeout must be finite and positive.")

    request_counts = distribute_requests(
        total_requests=repeats,
        concurrent_clients=concurrent_clients,
    )

    print(f"\nBenchmarking: {scenario.name} | Clients: {concurrent_clients}")

    reference_ranking = None

    # Establish a reference ranking and warm shared resources.
    with requests.Session() as session:
        for index in range(warmup):
            observation = send_request(
                session=session,
                base_url=base_url,
                scenario=scenario,
                timeout=timeout,
            )

            validation = validate_observation(
                observation,
                scenario,
            )

            if not validation.valid:
                raise RuntimeError(f"Warm-up failed: {validation.errors}")

            if index == 0:
                reference_ranking = validation.ranking_signature

            elif validation.ranking_signature != reference_ranking:
                raise RuntimeError("Unstable reference ranking.")

    # Synchronize clients before the measured phase.

    monitor = (
        ResourceMonitor(
            pid=server_pid,
            interval=sampling_interval,
        )
        if server_pid is not None
        else None
    )

    timing = {}

    def start_measurement():

        if monitor is not None:
            monitor.start()

        timing["started"] = perf_counter()

    barrier = Barrier(
        concurrent_clients + 1,
        action=start_measurement,
    )

    def run_client(
        client_id: int,
        request_count: int,
    ) -> list[dict[str, Any]]:
        """Run one independent HTTP client."""

        records = []

        try:
            with requests.Session() as session:
                # Establish this client's HTTP connection.
                observation = send_request(
                    session=session,
                    base_url=base_url,
                    scenario=scenario,
                    timeout=timeout,
                )

                validation = validate_observation(
                    observation,
                    scenario,
                )

                if not validation.valid:
                    raise RuntimeError(
                        f"Client {client_id} warm-up failed: {validation.errors}"
                    )

                if validation.ranking_signature != reference_ranking:
                    raise RuntimeError(f"Client {client_id} warm-up ranking mismatch.")

                barrier.wait(timeout=timeout + 30.0)

                for request_index in range(request_count):
                    observation = send_request(
                        session=session,
                        base_url=base_url,
                        scenario=scenario,
                        timeout=timeout,
                    )

                    validation = validate_observation(
                        observation,
                        scenario,
                    )

                    record = build_observation_record(
                        observation,
                        validation,
                    )

                    record["client_id"] = client_id
                    record["client_request_index"] = request_index + 1

                    records.append(record)

        except Exception:
            barrier.abort()
            raise

        return records

    observations = []

    try:
        with ThreadPoolExecutor(max_workers=concurrent_clients) as executor:
            futures = [
                executor.submit(
                    run_client,
                    client_id,
                    request_count,
                )
                for client_id, request_count in enumerate(
                    request_counts,
                    start=1,
                )
            ]

            try:
                barrier.wait(timeout=timeout + 30.0)

            except Exception:
                barrier.abort()

                for future in futures:
                    future.result()

                raise

            for future in futures:
                observations.extend(future.result())

            elapsed_seconds = perf_counter() - timing["started"]

    finally:
        if monitor is not None and "started" in timing:
            monitor.stop()

    resource_usage = monitor.summary() if monitor is not None else None

    if len(observations) != repeats:
        raise RuntimeError("Measured request count mismatch.")

    summary = aggregate_observations(
        observations=observations,
        elapsed_seconds=elapsed_seconds,
        reference_ranking=reference_ranking,
    )

    return {
        "scenario": scenario.name,
        "mode": "concurrent",
        "method": scenario.method,
        "path": scenario.path,
        "payload": scenario.payload,
        "concurrent_clients": concurrent_clients,
        "reference_warmup_requests": warmup,
        "client_warmup_requests": concurrent_clients,
        "warmup_requests": (warmup + concurrent_clients),
        "requests_per_client": request_counts,
        "reference_ranking": (
            list(reference_ranking) if reference_ranking is not None else None
        ),
        **summary,
        "observations": observations,
        "resource_usage": resource_usage,
    }


def build_parser() -> argparse.ArgumentParser:
    """Create the recommendation benchmark CLI."""

    parser = argparse.ArgumentParser(
        description="Benchmark the recommendation REST API.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # -------------------------------------------------
    # API connection
    # -------------------------------------------------

    connection = parser.add_argument_group("API connection")

    connection.add_argument(
        "--base-url",
        default=DEFAULT_BASE_URL,
        help="Base URL of the benchmark API server.",
    )

    connection.add_argument(
        "--timeout",
        type=float,
        default=DEFAULT_TIMEOUT,
        help="HTTP request timeout in seconds.",
    )

    # -------------------------------------------------
    # Dataset and model configuration
    # -------------------------------------------------

    dataset = parser.add_argument_group("Dataset and model configuration")

    dataset.add_argument(
        "--asset-id",
        default=QUERY_ASSET_ID,
        help="Indexed query asset identifier.",
    )

    dataset.add_argument(
        "--model-version",
        default=None,
        help=(
            "Aesthetic model version. If omitted, "
            "resolve it from API statistics during execution."
        ),
    )

    dataset.add_argument(
        "--median-file-size",
        type=int,
        default=12737,
        help="File-size threshold for the filtered scenario.",
    )

    # -------------------------------------------------
    # Benchmark configuration
    # -------------------------------------------------

    benchmark = parser.add_argument_group("Benchmark configuration")

    benchmark.add_argument(
        "--mode",
        choices=SUPPORTED_BENCHMARK_MODES,
        default="sequential",
        help="Benchmark execution mode.",
    )

    benchmark.add_argument(
        "--scenarios",
        nargs="+",
        choices=("all", *SUPPORTED_SCENARIOS),
        default=["all"],
        help="Benchmark scenarios to execute.",
    )

    benchmark.add_argument(
        "--warmup",
        type=int,
        default=DEFAULT_WARMUP,
        help="Number of reference warm-up requests per scenario.",
    )

    benchmark.add_argument(
        "--repeats",
        type=int,
        default=DEFAULT_REPEATS,
        help="Number of measured requests per configuration.",
    )

    benchmark.add_argument(
        "--clients",
        nargs="+",
        type=int,
        default=list(DEFAULT_CONCURRENT_CLIENTS),
        help="Concurrent client counts.",
    )

    # -------------------------------------------------
    # Server resource monitoring
    # -------------------------------------------------

    monitoring = parser.add_argument_group("Server resource monitoring")

    monitoring.add_argument(
        "--server-pid",
        type=int,
        default=None,
        help="PID of the API server process to monitor.",
    )

    monitoring.add_argument(
        "--server-threads",
        type=int,
        default=None,
        help="Operator-reported PyTorch intra-op thread count.",
    )

    monitoring.add_argument(
        "--server-interop-threads",
        type=int,
        default=None,
        help="Operator-reported PyTorch inter-op thread count.",
    )

    monitoring.add_argument(
        "--sampling-interval",
        type=float,
        default=DEFAULT_SAMPLING_INTERVAL,
        help="Resource sampling interval in seconds.",
    )

    # -------------------------------------------------
    # Reporting
    # -------------------------------------------------

    reporting = parser.add_argument_group("Reporting")

    reporting.add_argument(
        "--output",
        type=Path,
        default=Path(DEFAULT_OUTPUT_PATH),
        help="Path of the JSON benchmark report.",
    )

    reporting.add_argument(
        "--list-scenarios",
        action="store_true",
        help="Display scenario payloads without executing requests.",
    )

    return parser


def validate_arguments(
    parser: argparse.ArgumentParser,
    args: argparse.Namespace,
) -> None:
    """Validate benchmark command-line arguments."""

    if not args.base_url.strip():
        parser.error("Base URL must not be empty.")

    if not args.base_url.startswith(("http://", "https://")):
        parser.error("Base URL must start with http:// or https://.")

    if not isfinite(args.timeout) or args.timeout <= 0:
        parser.error("Timeout must be finite and positive.")

    if args.median_file_size < 1:
        parser.error("Median file size must be positive.")

    if args.warmup < 1:
        parser.error("Warm-up requests must be positive.")

    if args.repeats < 1:
        parser.error("Measured requests must be positive.")

    if any(client < 1 for client in args.clients):
        parser.error("Concurrent client counts must be positive.")

    if len(args.clients) != len(set(args.clients)):
        parser.error("Concurrent client counts must be unique.")

    if args.mode in ("concurrent", "both"):
        if any(client > args.repeats for client in args.clients):
            parser.error(
                "Concurrent clients cannot exceed the number of measured requests."
            )

    if "all" in args.scenarios:
        if len(args.scenarios) != 1:
            parser.error("'all' cannot be combined with individual scenarios.")

    if len(args.scenarios) != len(set(args.scenarios)):
        parser.error("Scenario names must be unique.")

    if args.server_pid is not None:
        if args.server_pid < 1:
            parser.error("Server PID must be positive.")

    if args.server_threads is not None:
        if args.server_threads < 1:
            parser.error("Server threads must be positive.")

    if args.server_interop_threads is not None:
        if args.server_interop_threads < 1:
            parser.error("Server inter-op threads must be positive.")

    if not isfinite(args.sampling_interval) or args.sampling_interval <= 0:
        parser.error("Sampling interval must be finite and positive.")

    if args.model_version is not None:
        if not args.model_version.strip():
            parser.error("Model version must not be empty.")

    if args.output.suffix.lower() != ".json":
        parser.error("Output path must have a .json extension.")


def resolve_selected_scenarios(
    selected: list[str],
    scenarios: dict[str, BenchmarkScenario],
) -> dict[str, BenchmarkScenario]:
    """Resolve the scenarios selected through the CLI."""

    if not selected:
        raise ValueError("At least one scenario must be selected.")

    if selected == ["all"]:
        return dict(scenarios)

    if "all" in selected:
        raise ValueError("'all' cannot be combined with other scenarios.")

    if len(selected) != len(set(selected)):
        raise ValueError("Duplicate scenario names are not allowed.")

    unknown = set(selected) - set(scenarios)

    if unknown:
        raise ValueError(f"Unknown scenarios: {sorted(unknown)}")

    return {name: scenarios[name] for name in selected}


def execute_benchmarks(
    args: argparse.Namespace,
    preflight: dict,
    scenarios: dict[str, BenchmarkScenario],
) -> list[dict]:
    """Execute selected benchmark configurations."""

    results = []

    base_url = preflight["base_url"]

    def verify_process() -> None:
        if args.server_pid is None:
            return

        current = validate_server_process(
            args.server_pid,
            base_url,
        )

        original = preflight["server_process"]

        if current["creation_time"] != original["creation_time"]:
            raise PreflightError("Server process changed during benchmarking.")

    if args.mode in ("sequential", "both"):
        print()
        print("=" * 90)
        print("SEQUENTIAL BENCHMARK")
        print("=" * 90)

        with requests.Session() as session:
            for scenario in scenarios.values():
                verify_process()

                result = benchmark_sequential(
                    session=session,
                    base_url=base_url,
                    scenario=scenario,
                    warmup=args.warmup,
                    repeats=args.repeats,
                    timeout=args.timeout,
                    server_pid=args.server_pid,
                    sampling_interval=args.sampling_interval,
                )

                results.append(result)

                print_benchmark_summary(result)

    if args.mode in ("concurrent", "both"):
        print()
        print("=" * 90)
        print("CONCURRENT BENCHMARK")
        print("=" * 90)

        for scenario in scenarios.values():
            for clients in sorted(args.clients):
                verify_process()

                result = benchmark_concurrent(
                    base_url=base_url,
                    scenario=scenario,
                    concurrent_clients=clients,
                    warmup=args.warmup,
                    repeats=args.repeats,
                    timeout=args.timeout,
                    server_pid=args.server_pid,
                    sampling_interval=args.sampling_interval,
                )

                results.append(result)

                print_benchmark_summary(result)

    verify_process()

    return results


def main() -> int:
    """Execute the recommendation API benchmark CLI."""

    parser = build_parser()
    args = parser.parse_args()

    validate_arguments(parser, args)

    if args.list_scenarios:
        scenarios = build_scenarios(
            asset_id=args.asset_id,
            model_version=(args.model_version or "scenario-preview-model-version"),
            median_file_size=args.median_file_size,
        )

        selected = resolve_selected_scenarios(
            args.scenarios,
            scenarios,
        )

        for scenario in selected.values():
            print(f"{scenario.name:<32} | {scenario.method:<4} | {scenario.path}")

            if scenario.payload is not None:
                print(
                    json.dumps(
                        scenario.payload,
                        indent=2,
                    )
                )

            print()

        print(f"Total scenarios: {len(selected)}")

        return 0

    started = time.perf_counter()

    try:
        preflight = run_preflight(
            base_url=args.base_url,
            asset_id=args.asset_id,
            output=args.output,
            requested_model_version=args.model_version,
            server_pid=args.server_pid,
            server_threads=args.server_threads,
            server_interop_threads=(args.server_interop_threads),
            timeout=args.timeout,
        )

        scenarios = build_scenarios(
            asset_id=args.asset_id,
            model_version=preflight["aesthetic_model_version"],
            median_file_size=args.median_file_size,
        )

        selected = resolve_selected_scenarios(
            args.scenarios,
            scenarios,
        )

        configuration = {
            "base_url": preflight["base_url"],
            "mode": args.mode,
            "scenarios": list(selected),
            "warmup": args.warmup,
            "repeats": args.repeats,
            "clients": sorted(args.clients),
            "timeout": args.timeout,
            "asset_id": args.asset_id,
            "model_version": preflight["aesthetic_model_version"],
            "median_file_size": args.median_file_size,
            "server_pid": args.server_pid,
            "server_threads": args.server_threads,
            "server_interop_threads": (args.server_interop_threads),
            "sampling_interval": args.sampling_interval,
            "output": preflight["output_path"],
        }

        print()
        print("BENCHMARK CONFIGURATION")
        print(json.dumps(configuration, indent=2))

        results = execute_benchmarks(
            args,
            preflight,
            selected,
        )

        with requests.Session() as session:
            final_statistics = validate_dataset_statistics(
                fetch_json(
                    session,
                    preflight["base_url"],
                    "/recommendation/stats",
                    args.timeout,
                )
            )

        elapsed = time.perf_counter() - started

        report = build_report(
            preflight=preflight,
            configuration=configuration,
            results=results,
            final_statistics=final_statistics,
            elapsed_seconds=elapsed,
        )

        output = save_report(
            report,
            Path(preflight["output_path"]),
        )

        print_final_summary(report)

        print(f"\nReport saved: {output}")

        return 0 if report["benchmark_success"] else 1

    except (
        PreflightError,
        RuntimeError,
        ValueError,
        OSError,
    ) as exc:
        print(
            f"Benchmark failed: {exc}",
            file=sys.stderr,
        )

        return 1


if __name__ == "__main__":
    raise SystemExit(main())
