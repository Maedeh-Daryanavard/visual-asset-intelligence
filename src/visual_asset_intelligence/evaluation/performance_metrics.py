"""Computational performance metrics."""

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PerformanceMetrics:
    request_count: int
    successful_requests: int
    failed_requests: int
    failure_rate: float
    mean_ms: float | None
    median_ms: float | None
    std_ms: float | None
    min_ms: float | None
    max_ms: float | None
    p95_ms: float | None
    p99_ms: float | None
    throughput_rps: float


def calculate_performance_metrics(
    latencies_ms: Sequence[float],
    elapsed_seconds: float,
    failed_requests: int = 0,
) -> PerformanceMetrics:
    values = np.asarray(
        latencies_ms,
        dtype=np.float64,
    )

    if values.ndim != 1:
        raise ValueError("Expected one-dimensional latencies")

    if not np.isfinite(values).all():
        raise ValueError("Non-finite latency values")

    if np.any(values < 0):
        raise ValueError("Negative latency values")

    if not math.isfinite(elapsed_seconds) or elapsed_seconds <= 0:
        raise ValueError("Invalid elapsed time")

    if (
        not isinstance(failed_requests, int)
        or isinstance(failed_requests, bool)
        or failed_requests < 0
    ):
        raise ValueError("Invalid failed request count")

    successful = int(values.size)
    total = successful + failed_requests

    if total == 0:
        raise ValueError("No measured requests")

    return PerformanceMetrics(
        request_count=total,
        successful_requests=successful,
        failed_requests=failed_requests,
        failure_rate=failed_requests / total,
        mean_ms=float(values.mean()) if successful else None,
        median_ms=(float(np.median(values)) if successful else None),
        std_ms=float(values.std()) if successful else None,
        min_ms=float(values.min()) if successful else None,
        max_ms=float(values.max()) if successful else None,
        p95_ms=(float(np.percentile(values, 95)) if successful else None),
        p99_ms=(float(np.percentile(values, 99)) if successful else None),
        throughput_rps=successful / elapsed_seconds,
    )
