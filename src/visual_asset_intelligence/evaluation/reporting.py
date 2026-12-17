"""Validate evaluation provenance and build a public aggregate-only summary."""

import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from statistics import mean

METHODS = ("M1", "M2", "M3", "M4", "M5", "M6")
PROFILES = (
    "color-high",
    "color-low",
    "composition-high",
    "composition-low",
    "content-high",
    "content-low",
)
CUTOFFS = (1, 5, 10, 20)
METRICS = ("ndcg", "precision", "recall", "mean_aesthetic", "scene_match")
FILES = {
    "prediction": "prediction_metrics.json",
    "comparison": "comparative_evaluation.json",
    "robustness": "robustness_analysis.json",
    "performance": "computational_performance.json",
}


def read_reports(directory: Path):
    reports = {}
    digests = {}
    for key, name in FILES.items():
        raw = (directory / name).read_bytes()
        reports[key] = json.loads(raw)
        digests[key] = hashlib.sha256(raw).hexdigest()
    return reports, digests


def finite_number(value):
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
    ):
        raise ValueError(f"Invalid numerical result: {value}")
    return value


def build_public_summary(reports, digests):
    """Export no individual query/asset identifiers, local paths, or raw labels."""
    prediction = reports["prediction"]
    comparison = reports["comparison"]
    robustness = reports["robustness"]
    performance = reports["performance"]
    provenance = comparison["provenance"]
    if any(
        report["status"] != "passed" for report in (comparison, robustness, performance)
    ):
        raise ValueError("An evaluation stage did not pass")
    if (
        robustness["provenance"] != provenance
        or performance["provenance"] != provenance
        or prediction["manifest_sha256"] != provenance["manifest_sha256"]
        or robustness["source_sha256"] != digests["comparison"]
        or performance["comparison_sha256"] != digests["comparison"]
        or prediction["model_name"] != comparison["aesthetic_model"]
        or prediction["model_version"] != comparison["aesthetic_model_version"]
    ):
        raise ValueError("Evaluation provenance mismatch")
    if (
        prediction["asset_count"] != 872
        or prediction["overall"]["sample_count"] != 872
        or prediction["scene_classification"]["sample_count"] != 834
        or len(prediction["attributes"]) != 11
        or comparison["query_counts"] != {"visual": 30, "text": 20, "hybrid": 30}
        or comparison["candidate_k"] != 50
        or comparison["rrf_k"] != 60
        or tuple(comparison["cutoffs"]) != CUTOFFS
        or robustness["paired_query_count"] != 30
        or robustness["validated_metric_rows"] != 7200
        or performance["candidate_k"] != 50
        or performance["top_k"] != 5
        or performance["profile_for_M6"] != "color-high"
    ):
        raise ValueError("Unexpected evaluation design")

    summary_index = {}
    for row in comparison["summary"]:
        if row["cohort"] != "paired_hybrid":
            continue
        key = (row["method"], row["profile"], row["k"])
        if key in summary_index or row["query_count"] != 30:
            raise ValueError("Invalid paired summary")
        summary_index[key] = row["metrics"]

    quality = []
    for k in CUTOFFS:
        for method in METHODS:
            if method == "M6":
                metrics = {
                    name: mean(
                        finite_number(summary_index[(method, profile, k)][name])
                        for profile in PROFILES
                    )
                    for name in METRICS
                }
            else:
                metrics = {
                    name: finite_number(summary_index[(method, "", k)][name])
                    for name in METRICS
                }
            quality.append({"method": method, "k": k, **metrics})

    profiles = []
    for profile in PROFILES:
        metrics = summary_index[("M6", profile, 5)]
        baseline = summary_index[("M6-no-preference", profile, 5)]
        profiles.append(
            {
                "profile": profile,
                **{name: finite_number(metrics[name]) for name in METRICS},
                "preference_match": finite_number(metrics["preference_match"]),
                "control_preference_match": finite_number(baseline["preference_match"]),
            }
        )

    contrasts = []
    for row in robustness["contrasts"]:
        if row["k"] != 5:
            continue
        if row["all_scenes"]["query_count"] != 30:
            raise ValueError("Invalid robustness query count")
        contrasts.append(
            {
                "method": row["method"],
                "control": row["control"],
                "profile": row["profile"],
                "metric": row["metric"],
                "delta": finite_number(row["all_scenes"]["mean_delta"]),
                "ci95": [
                    finite_number(value)
                    for value in row["all_scenes"]["scene_macro_ci95"]
                ],
                "without_other": finite_number(
                    row["without_other_queries"]["mean_delta"]
                ),
            }
        )

    primary_preferences = [
        row
        for row in contrasts
        if row["method"] == "M6"
        and row["control"] == "M6-no-preference"
        and row["metric"] == "preference_match"
    ]
    if len(primary_preferences) != len(PROFILES) or {
        row["profile"] for row in primary_preferences
    } != set(PROFILES):
        raise ValueError("Incomplete personalized effect results")

    measurements = performance["measurements"]
    if (
        performance["repeats"] != 5
        or len(performance["measured_queries"]) != 10
        or len(measurements) != 300
        or Counter(row["method"] for row in measurements) != dict.fromkeys(METHODS, 50)
        or not all(row["ranking_matches"] is True for row in measurements)
    ):
        raise ValueError("Invalid benchmark coverage or ranking consistency")

    latency = []
    for method in METHODS:
        row = performance["summary"][method]
        if (
            row["request_count"] != 50
            or row["ranking_match_count"] != 50
            or row["successful_requests"] != 50
            or row["failed_requests"] != 0
        ):
            raise ValueError("Incomplete method benchmark")
        latency.append(
            {
                "method": method,
                **{
                    key: finite_number(row[key])
                    for key in (
                        "mean_ms",
                        "median_ms",
                        "p95_ms",
                        "p99_ms",
                        "throughput_rps",
                    )
                },
                "requests": row["request_count"],
                "ranking_matches": row["ranking_match_count"],
            }
        )

    return {
        "status": "passed",
        "dataset": "AADB",
        "asset_count": prediction["asset_count"],
        "scene_reference_count": prediction["scene_classification"]["sample_count"],
        "provenance": provenance,
        "source_sha256": digests,
        "aesthetic_model": comparison["aesthetic_model"],
        "aesthetic_model_version": comparison["aesthetic_model_version"],
        "query_counts": comparison["query_counts"],
        "candidate_k": comparison["candidate_k"],
        "rrf_k": comparison["rrf_k"],
        "cutoffs": comparison["cutoffs"],
        "weights": comparison["weights"],
        "overall_prediction": prediction["overall"],
        "attribute_prediction": prediction["attributes"],
        "mean_attribute_srcc": prediction["mean_attribute_srcc"],
        "scene_classification": {
            name: prediction["scene_classification"][name]
            for name in (
                "sample_count",
                "accuracy",
                "balanced_accuracy",
                "macro_f1",
                "weighted_f1",
                "labels",
                "confusion_matrix",
            )
        },
        "paired_quality": quality,
        "personalized_quality_at_5": profiles,
        "paired_effects_at_5": contrasts,
        "opposite_profiles_at_5": [
            row for row in robustness["opposite_profile_effects"] if row["k"] == 5
        ],
        "bootstrap_seed": robustness["bootstrap_seed"],
        "bootstrap_resamples": robustness["bootstrap_resamples"],
        "benchmark_scope": performance["scope"],
        "benchmark_profile": performance["profile_for_M6"],
        "benchmark_threads": performance["torch_threads"],
        "benchmark_requests": len(measurements),
        "benchmark_summary": latency,
        "limitations": [
            *robustness["limitations"],
            *performance["limitations"],
            "M6 quality averages six synthetic profiles; its latency uses color-high.",
            "Only exact-content duplicates and available split overlaps were removed.",
            "The historical model-training provenance is not independently verified.",
        ],
    }
