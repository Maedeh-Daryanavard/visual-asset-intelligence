"""Paired, scene-clustered sensitivity analysis for comparative evaluation."""

import math
import random
from collections import Counter, defaultdict
from statistics import mean, median

PROFILES = tuple(
    sorted(
        f"{group}-{direction}"
        for group in ("color", "content", "composition")
        for direction in ("high", "low")
    )
)
CUTOFFS = (1, 5, 10, 20)
SCENES = (
    "animal",
    "architecture",
    "cityscape",
    "human",
    "indoor",
    "landscape",
    "night",
    "other",
    "plant",
    "static",
)
BASE_METHODS = ("M1", "M2", "M3", "M4", "M5", "M6-no-preference")
PROFILE_METHODS = ("M6", "M6-no-aesthetic", "M6-no-context")
QUALITY_METRICS = ("ndcg", "precision", "mean_aesthetic", "scene_match")


def percentile(values, probability):
    if not values or not 0 <= probability <= 1:
        raise ValueError("Invalid percentile inputs")
    values = sorted(values)
    position = probability * (len(values) - 1)
    lower = int(position)
    upper = min(lower + 1, len(values) - 1)
    return values[lower] + (values[upper] - values[lower]) * (position - lower)


def paired_cluster_statistics(deltas, *, seed=42, resamples=2000):
    """Resample whole scene clusters; queries and paired methods stay together."""
    if resamples < 1:
        raise ValueError("Bootstrapping requires positive resamples")
    groups = defaultdict(list)
    for scene, delta in deltas:
        if not math.isfinite(delta):
            raise ValueError("Non-finite paired difference")
        groups[scene].append(delta)
    if len(groups) < 2:
        raise ValueError("At least two scene clusters are required")

    scene_means = {scene: mean(values) for scene, values in sorted(groups.items())}
    counts = {scene: len(values) for scene, values in sorted(groups.items())}
    values = [value for entries in groups.values() for value in entries]
    clusters = list(scene_means.values())
    rng = random.Random(seed)
    bootstrap = [mean(rng.choices(clusters, k=len(clusters))) for _ in range(resamples)]
    tolerance = 1e-8
    return {
        "query_count": len(values),
        "scene_count": len(clusters),
        "scene_query_counts": counts,
        "mean_delta": mean(values),
        "scene_macro_mean_delta": mean(clusters),
        "median_delta": median(values),
        "positive_count": sum(value > tolerance for value in values),
        "negative_count": sum(value < -tolerance for value in values),
        "tie_count": sum(abs(value) <= tolerance for value in values),
        "scene_macro_ci95": [
            percentile(bootstrap, 0.025),
            percentile(bootstrap, 0.975),
        ],
        "per_scene_mean_delta": scene_means,
    }


def validate_paired_rows(report):
    """Require the full paired factorial design rather than silently dropping rows."""
    if (
        report["status"] != "passed"
        or report["query_counts"] != {"visual": 30, "text": 20, "hybrid": 30}
        or tuple(report["cutoffs"]) != CUTOFFS
    ):
        raise ValueError("Unexpected comparative report design")
    query_scenes = {}
    for entry in report["query_rankings"]:
        if entry["modality"] == "hybrid":
            query_id = entry["query_id"]
            if query_id in query_scenes:
                raise ValueError("Duplicate hybrid query")
            query_scenes[query_id] = entry["target_scene"]
    if Counter(query_scenes.values()) != dict.fromkeys(SCENES, 3):
        raise ValueError("Expected three hybrid queries per scene")

    variants = {
        (method, profile) for method in BASE_METHODS for profile in ("", *PROFILES)
    } | {(method, profile) for method in PROFILE_METHODS for profile in PROFILES}
    expected = {
        (query_id, method, profile, k)
        for query_id in query_scenes
        for method, profile in variants
        for k in CUTOFFS
    }
    index = {}
    for row in report["per_query_metrics"]:
        if row["cohort"] != "paired_hybrid":
            continue
        key = (row["query_id"], row["method"], row["profile"], row["k"])
        if key in index:
            raise ValueError(f"Duplicate paired row: {key}")
        if query_scenes.get(row["query_id"]) != row["scene"]:
            raise ValueError("Inconsistent query scene")
        metrics = row["metrics"]
        names = (
            (*QUALITY_METRICS, "preference_match")
            if row["profile"]
            else (QUALITY_METRICS)
        )
        for name in names:
            if not math.isfinite(metrics[name]) or not 0 <= metrics[name] <= 1:
                raise ValueError(f"Invalid paired metric: {key}/{name}")
        index[key] = row
    if set(index) != expected:
        raise ValueError(
            f"Incomplete paired design: {len(expected - set(index))} missing, "
            f"{len(set(index) - expected)} unexpected"
        )
    return query_scenes, index


def analyze_robustness(report, *, seed=42, resamples=2000):
    """Compare fixed methods, personalized controls and opposite profiles."""
    scenes, index = validate_paired_rows(report)
    contrasts = [
        ("M2", "M1", "", "ndcg"),
        ("M3", "M2", "", "ndcg"),
        ("M4", "M3", "", "mean_aesthetic"),
        ("M4", "M3", "", "ndcg"),
        ("M5", "M4", "", "ndcg"),
        ("M5", "M4", "", "mean_aesthetic"),
    ]
    for profile in PROFILES:
        for control in ("M6-no-preference", "M6-no-aesthetic", "M6-no-context"):
            contrasts.extend(
                ("M6", control, profile, metric)
                for metric in ("preference_match", "ndcg", "mean_aesthetic")
            )

    results = []
    for method, control, profile, metric in contrasts:
        for k in CUTOFFS:
            deltas = []
            for query, scene in sorted(scenes.items()):
                first = index[(query, method, profile, k)]["metrics"][metric]
                second = index[(query, control, profile, k)]["metrics"][metric]
                deltas.append((scene, first - second))
            results.append(
                {
                    "method": method,
                    "control": control,
                    "profile": profile,
                    "metric": metric,
                    "k": k,
                    "all_scenes": paired_cluster_statistics(
                        deltas, seed=seed, resamples=resamples
                    ),
                    "without_other_queries": paired_cluster_statistics(
                        [item for item in deltas if item[0] != "other"],
                        seed=seed,
                        resamples=resamples,
                    ),
                }
            )

    direction_results = []
    for group in ("color", "composition", "content"):
        for k in CUTOFFS:
            deltas = []
            for query, scene in sorted(scenes.items()):
                high = index[(query, "M6", f"{group}-high", k)]["metrics"]
                low = index[(query, "M6", f"{group}-low", k)]["metrics"]
                delta = high["preference_match"] + low["preference_match"] - 1.0
                deltas.append((scene, delta))
            direction_results.append(
                {
                    "attribute_group": group,
                    "k": k,
                    "all_scenes": paired_cluster_statistics(
                        deltas, seed=seed, resamples=resamples
                    ),
                    "without_other_queries": paired_cluster_statistics(
                        [item for item in deltas if item[0] != "other"],
                        seed=seed,
                        resamples=resamples,
                    ),
                }
            )

    return {
        "status": "passed",
        "paired_query_count": len(scenes),
        "validated_metric_rows": len(index),
        "bootstrap_seed": seed,
        "bootstrap_resamples": resamples,
        "interval_method": "paired_scene_cluster_percentile_exploratory",
        "limitations": [
            "Scene proxy relevance and synthetic preferences are not human judgments.",
            "Only ten scene clusters; confidence intervals are exploratory.",
            "No multiplicity correction; no formal significance claim is made.",
            "Sensitivity omits other queries, not other candidates.",
            "No parameters are tuned using this test report.",
        ],
        "contrasts": results,
        "opposite_profile_effects": direction_results,
    }
