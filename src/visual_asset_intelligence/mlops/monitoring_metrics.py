"""Descriptive performance summaries of bounded, observed telemetry windows."""

import math
from collections import Counter, defaultdict
from collections.abc import Sequence
from datetime import datetime, timedelta
from statistics import fmean

from visual_asset_intelligence.mlops.telemetry import MAX_EVENTS, InferenceEvent

OUTCOMES = (
    "inferred",
    "cache_hit",
    "busy",
    "unavailable",
    "invalid_image",
    "conflict",
    "error",
)
SUCCESS_OUTCOMES = {"inferred", "cache_hit"}


def _percentile(sorted_values: list[float], percentile: float) -> float:
    index = (len(sorted_values) - 1) * percentile
    lower = math.floor(index)
    upper = math.ceil(index)
    return sorted_values[lower] + (sorted_values[upper] - sorted_values[lower]) * (
        index - lower
    )


def distribution(values: Sequence[float]) -> dict:
    """Count and linearly interpolated empirical percentiles; empty means unknown."""
    if any(not math.isfinite(value) for value in values):
        raise ValueError("Non-finite monitoring metric.")
    ordered = sorted(values)
    count = len(ordered)
    return {
        "count": count,
        "mean": fmean(ordered) if count else None,
        "min": ordered[0] if count else None,
        "p50": _percentile(ordered, 0.5) if count else None,
        "p95": _percentile(ordered, 0.95) if count else None,
        "p99": _percentile(ordered, 0.99) if count else None,
        "max": ordered[-1] if count else None,
    }


def _resource_metrics(events: Sequence[InferenceEvent]) -> dict:
    samples = [event.resources for event in events if event.resources is not None]
    return {
        "operations": len(events),
        "sampled_operations": len(samples),
        "missing_samples": len(events) - len(samples),
        "coverage": len(samples) / len(events) if events else None,
        "process_cpu_time_ms": distribution([s.process_cpu_time_ms for s in samples]),
        "process_cpu_percent": distribution([s.process_cpu_percent for s in samples]),
        "process_rss_before_mib": distribution([s.rss_before_mib for s in samples]),
        "process_rss_after_mib": distribution([s.rss_after_mib for s in samples]),
        "host_available_ram_mib": distribution(
            [s.host_available_ram_mib for s in samples]
        ),
        "host_ram_used_percent": distribution(
            [s.host_ram_used_percent for s in samples]
        ),
    }


def _summarize(events: Sequence[InferenceEvent], window_seconds: float) -> dict:
    counts = Counter(event.outcome for event in events)
    total = len(events)
    successful = sum(counts[status] for status in SUCCESS_OUTCOMES)
    failed = total - successful
    service_errors = counts["unavailable"] + counts["error"]
    fresh = [event for event in events if event.outcome == "inferred"]
    cached = [event for event in events if event.outcome == "cache_hit"]
    return {
        "operations": total,
        "successful_operations": successful,
        "failed_operations": failed,
        "fresh_inferences": len(fresh),
        "cache_hits": len(cached),
        "outcomes": {status: counts[status] for status in OUTCOMES},
        "failure_rate": failed / total if total else None,
        "service_error_rate": service_errors / total if total else None,
        "busy_rate": counts["busy"] / total if total else None,
        "cache_hit_rate": len(cached) / total if total else None,
        "observed_operations_per_second": total / window_seconds,
        "observed_successes_per_second": successful / window_seconds,
        "observed_inferences_per_second": len(fresh) / window_seconds,
        "operation_latency_ms": distribution([e.operation_ms for e in events]),
        "inference_latency_ms": distribution(
            [e.inference_ms for e in fresh if e.inference_ms is not None]
        ),
        "cache_operation_latency_ms": distribution([e.operation_ms for e in cached]),
        "resources": _resource_metrics(events),
        "fresh_inference_resources": _resource_metrics(fresh),
    }


def performance_report(
    events: Sequence[InferenceEvent],
    *,
    start: datetime,
    end: datetime,
    read_limit: int,
) -> dict:
    """Summarize committed rows completed in the half-open UTC window [start, end)."""
    if (
        start.utcoffset() != timedelta(0)
        or end.utcoffset() != timedelta(0)
        or start >= end
    ):
        raise ValueError("Expected an increasing UTC time window.")
    if type(read_limit) is not int or not 1 <= read_limit <= MAX_EVENTS:
        raise ValueError("Invalid telemetry read limit.")
    if len(events) > read_limit:
        raise ValueError("Telemetry input exceeds its declared read limit.")

    seconds = (end - start).total_seconds()
    selected = [event for event in events if start <= event.observed_at < end]
    groups = defaultdict(list)
    unmatched = defaultdict(list)
    for event in selected:
        # Never attribute a failed request to a checkpoint that was not acquired.
        if event.model_name is None:
            unmatched[event.requested_model].append(event)
        else:
            groups[event.model_name, event.model_version].append(event)

    return {
        "schema_version": 1,
        "scope": "retained_observed_iaqa_operations",
        "window": {
            "start_utc": start.isoformat(),
            "end_utc": end.isoformat(),
            "duration_seconds": seconds,
            "read_limit": read_limit,
            "rows_read": len(events),
            "read_limit_reached": len(events) == read_limit,
            "rows_in_window": len(selected),
            "complete_traffic_coverage": None,
        },
        "status": "observed" if selected else "no_observed_events",
        "totals": _summarize(selected, seconds),
        "by_model_version": [
            {
                "model_name": name,
                "model_version": version,
                "metrics": _summarize(items, seconds),
            }
            for (name, version), items in sorted(groups.items())
        ],
        "unattributed": [
            {
                "requested_model": selection,
                "metrics": _summarize(items, seconds),
            }
            for selection, items in sorted(
                unmatched.items(), key=lambda entry: entry[0] or ""
            )
        ],
        "limitations": [
            "Rates describe retained recorded operations, not true request traffic.",
            "Retention, dropped events, and prevalidation exclusions can omit traffic.",
            "Resource readings are process-wide endpoint samples, not per-model peaks.",
            "Checkpoint identity is not proof of full pipeline equivalence.",
        ],
    }
