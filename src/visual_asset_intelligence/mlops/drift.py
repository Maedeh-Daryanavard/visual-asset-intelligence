"""Descriptive prediction drift, separated by observed checkpoint identity."""

import math
from collections import Counter, defaultdict
from collections.abc import Sequence
from datetime import datetime, timedelta

from visual_asset_intelligence.datasets.aadb import SCENE_LABELS
from visual_asset_intelligence.mlops.drift_baseline import FEATURES, DriftBaseline
from visual_asset_intelligence.mlops.telemetry import MAX_EVENTS, InferenceEvent
from visual_asset_intelligence.recommendation.attribute_normalization import (
    ATTRIBUTE_RANGES,
)

DEFAULT_MIN_SAMPLES = 30
BINS = 10
PSI_EPSILON = 1e-6
BOUNDS = {"overall_score": (0.0, 1.0), **ATTRIBUTE_RANGES}


def _probabilities(counts):
    total = sum(counts)
    if total <= 0:
        raise ValueError("Nonempty distributions required.")
    return [count / total for count in counts]


def _distribution_drift(reference_counts, observed_counts):
    p, q = map(_probabilities, (reference_counts, observed_counts))
    if len(p) != len(q):
        raise ValueError("Distribution inventories differ.")
    scale = 1.0 + len(p) * PSI_EPSILON
    smooth_p = [(value + PSI_EPSILON) / scale for value in p]
    smooth_q = [(value + PSI_EPSILON) / scale for value in q]
    psi = math.fsum(
        (b - a) * math.log(b / a) for a, b in zip(smooth_p, smooth_q, strict=True)
    )
    jsd = 0.0
    for a, b in zip(p, q, strict=True):
        midpoint = (a + b) / 2
        if a:
            jsd += 0.5 * a * math.log2(a / midpoint)
        if b:
            jsd += 0.5 * b * math.log2(b / midpoint)
    return {
        "population_stability_index": max(0.0, psi),
        "jensen_shannon_divergence_bits": min(1.0, max(0.0, jsd)),
        "reference_fractions": p,
        "observed_fractions": q,
    }


def _histogram(values, low, high):
    # Underflow / 10 in-range bins / overflow. The upper endpoint is in-range.
    from bisect import bisect_right

    edges = [low + (high - low) * i / BINS for i in range(1, BINS)]
    counts = [0] * (BINS + 2)
    for value in values:
        if not math.isfinite(value):
            raise ValueError("Non-finite prediction value.")
        if value < low:
            counts[0] += 1
        elif value > high:
            counts[-1] += 1
        else:
            counts[1 + bisect_right(edges, value)] += 1
    return counts


def numeric_drift(reference, observed, bounds):
    """Compare native scores without clipping, using fixed and tail bins."""
    from scipy.stats import ks_2samp, wasserstein_distance

    low, high = bounds
    if not math.isfinite(low) or not math.isfinite(high) or not low < high:
        raise ValueError("Invalid histogram bounds.")
    ref_counts = _histogram(reference, low, high)
    obs_counts = _histogram(observed, low, high)
    result = _distribution_drift(ref_counts, obs_counts)
    ks = ks_2samp(reference, observed, alternative="two-sided", method="auto")
    distance = float(wasserstein_distance(reference, observed))
    if not all(math.isfinite(x) for x in (ks.statistic, ks.pvalue, distance)):
        raise ValueError("Non-finite drift statistic.")
    return {
        "reference_count": len(reference),
        "observed_count": len(observed),
        "ks_statistic": float(ks.statistic),
        "ks_pvalue_descriptive": float(ks.pvalue),
        "wasserstein_native_units": distance,
        "histogram": {
            "lower": low,
            "upper": high,
            "interior_bins": BINS,
            "includes_tails": True,
            "reference_counts": ref_counts,
            "observed_counts": obs_counts,
        },
        **result,
    }


def scene_drift(reference_counts, observed_counts):
    """Compare predicted scene frequencies using the same ten-class inventory."""
    if set(reference_counts) != set(SCENE_LABELS) or set(observed_counts) != set(
        SCENE_LABELS
    ):
        raise ValueError("Scene count inventory mismatch.")
    ref = [reference_counts[label] for label in SCENE_LABELS]
    obs = [observed_counts[label] for label in SCENE_LABELS]
    if any(type(n) is not int or n < 0 for n in (*ref, *obs)):
        raise ValueError("Invalid scene counts.")
    return {
        "labels": list(SCENE_LABELS),
        "reference_counts": ref,
        "observed_counts": obs,
        **_distribution_drift(ref, obs),
    }


def drift_report(
    baseline: DriftBaseline,
    events: Sequence[InferenceEvent],
    *,
    start: datetime,
    end: datetime,
    read_limit: int,
    min_samples: int = DEFAULT_MIN_SAMPLES,
) -> dict:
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
    if type(min_samples) is not int or not 2 <= min_samples <= MAX_EVENTS:
        raise ValueError("Invalid minimum sample count.")

    selected = [event for event in events if start <= event.observed_at < end]
    groups = defaultdict(list)
    for event in selected:
        if event.outcome == "inferred":
            groups[event.model_name, event.model_version].append(event.prediction)
    fresh_count = sum(len(items) for items in groups.values())
    results = []
    for ref in baseline.models:
        predictions = groups.pop((ref.model_name, ref.model_version), [])
        count = len(predictions)
        ready = min(count, ref.sample_count) >= min_samples
        features = None
        scenes = None
        if ready:
            features = {
                name: numeric_drift(
                    ref.features[name],
                    [
                        p.overall_score
                        if name == "overall_score"
                        else p.attributes[name]
                        for p in predictions
                    ],
                    BOUNDS[name],
                )
                for name in FEATURES
            }
            counts = Counter(p.scene_label for p in predictions)
            scenes = scene_drift(
                ref.scene_counts, {name: counts[name] for name in SCENE_LABELS}
            )
        results.append(
            {
                "model": ref.model,
                "model_name": ref.model_name,
                "model_version": ref.model_version,
                "reference_pipeline_version": ref.pipeline_version,
                "live_pipeline_equivalence": "unverified",
                "reference_count": ref.sample_count,
                "observed_count": count,
                "status": "evaluated" if ready else "insufficient_samples",
                "features": features,
                "predicted_scenes": scenes,
            }
        )
    unmatched = [
        {
            "model_name": name,
            "model_version": version,
            "observed_count": len(items),
            "status": "no_matching_reference",
        }
        for (name, version), items in sorted(groups.items())
    ]
    return {
        "schema_version": 1,
        "scope": "retained_fresh_prediction_distribution_drift",
        "status": (
            "evaluated"
            if any(r["status"] == "evaluated" for r in results)
            else "no_evaluable_model"
        ),
        "baseline_sha256": baseline.baseline_sha256,
        "manifest_sha256": baseline.manifest_sha256,
        "comparison_sha256": baseline.comparison_sha256,
        "min_samples_per_distribution": min_samples,
        "psi_probability_epsilon": PSI_EPSILON,
        "window": {
            "start_utc": start.isoformat(),
            "end_utc": end.isoformat(),
            "duration_seconds": (end - start).total_seconds(),
            "read_limit": read_limit,
            "rows_read": len(events),
            "read_limit_reached": len(events) == read_limit,
            "rows_in_window": len(selected),
            "complete_traffic_coverage": None,
        },
        "totals": {
            "operations": len(selected),
            "fresh_inferences": fresh_count,
            "excluded_non_fresh_operations": len(selected) - fresh_count,
            "matched_inferences": sum(r["observed_count"] for r in results),
            "unmatched_inferences": sum(r["observed_count"] for r in unmatched),
        },
        "by_model_version": results,
        "unmatched_versions": unmatched,
        "limitations": [
            "Reference is the benchmark prediction distribution, "
            "not production traffic.",
            "Live checkpoint identity does not establish pipeline equivalence.",
            "Prediction drift is not ground-truth error or concept drift.",
            "Repeated images and multiple comparisons limit KS p-value interpretation.",
            "Retention and dropped events can omit traffic; "
            "no deduplication is possible.",
            "No automatic alerts, model switching or retraining are performed.",
        ],
    }
