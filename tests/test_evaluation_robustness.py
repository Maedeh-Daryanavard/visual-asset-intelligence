"""Focused tests for pairing, bootstrap reproducibility and sensitivity."""

import unittest

from visual_asset_intelligence.evaluation.robustness import (
    BASE_METHODS,
    CUTOFFS,
    PROFILE_METHODS,
    PROFILES,
    QUALITY_METRICS,
    SCENES,
    analyze_robustness,
    paired_cluster_statistics,
    percentile,
    validate_paired_rows,
)


def synthetic_report():
    query_rankings = []
    rows = []
    variants = [
        (method, profile) for method in BASE_METHODS for profile in ("", *PROFILES)
    ] + [(method, profile) for method in PROFILE_METHODS for profile in PROFILES]
    for scene in SCENES:
        for i in range(3):
            query = f"hybrid-{scene}-{i}"
            query_rankings.append(
                {
                    "query_id": query,
                    "modality": "hybrid",
                    "target_scene": scene,
                }
            )
            for method, profile in variants:
                for k in CUTOFFS:
                    value = 0.6 if method == "M6" else 0.5
                    names = (
                        (*QUALITY_METRICS, "preference_match")
                        if profile
                        else (QUALITY_METRICS)
                    )
                    rows.append(
                        {
                            "query_id": query,
                            "scene": scene,
                            "method": method,
                            "profile": profile,
                            "k": k,
                            "cohort": "paired_hybrid",
                            "metrics": dict.fromkeys(names, value),
                        }
                    )
    return {
        "status": "passed",
        "query_counts": {"visual": 30, "text": 20, "hybrid": 30},
        "cutoffs": CUTOFFS,
        "query_rankings": query_rankings,
        "per_query_metrics": rows,
    }


class TestRobustness(unittest.TestCase):
    def test_percentile_interpolation(self):
        self.assertAlmostEqual(percentile([0, 10], 0.25), 2.5)

    def test_constant_effect(self):
        result = paired_cluster_statistics([("a", 0.1), ("b", 0.1)], resamples=20)
        self.assertAlmostEqual(result["mean_delta"], 0.1)
        self.assertEqual(result["positive_count"], 2)
        for bound in result["scene_macro_ci95"]:
            self.assertAlmostEqual(bound, 0.1)

    def test_reproducibility(self):
        deltas = [("a", 0.2), ("a", 0.3), ("b", -0.1), ("c", 0.0)]
        result = paired_cluster_statistics(deltas, seed=7, resamples=100)
        self.assertEqual(
            result, paired_cluster_statistics(deltas, seed=7, resamples=100)
        )
        self.assertEqual(result["tie_count"], 1)
        self.assertEqual(result["negative_count"], 1)
        self.assertEqual(result["positive_count"], 2)

    def test_macro_vs_micro(self):
        result = paired_cluster_statistics(
            [("a", 1.0), ("a", 1.0), ("b", 0.0)], resamples=10
        )
        self.assertAlmostEqual(result["mean_delta"], 2 / 3)
        self.assertAlmostEqual(result["scene_macro_mean_delta"], 0.5)

    def test_single_cluster_fails(self):
        with self.assertRaisesRegex(ValueError, "two scene"):
            paired_cluster_statistics([("a", 0.1)])

    def test_complete_design(self):
        scenes, index = validate_paired_rows(synthetic_report())
        self.assertEqual(len(scenes), 30)
        self.assertEqual(len(index), 7200)

    def test_missing_profile_row_fails(self):
        report = synthetic_report()
        report["per_query_metrics"].pop()
        with self.assertRaisesRegex(ValueError, "Incomplete paired design"):
            validate_paired_rows(report)

    def test_duplicate_row_fails(self):
        report = synthetic_report()
        report["per_query_metrics"].append(report["per_query_metrics"][0])
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            validate_paired_rows(report)

    def test_inconsistent_scene_fails(self):
        report = synthetic_report()
        report["per_query_metrics"][0]["scene"] = "other"
        with self.assertRaisesRegex(ValueError, "Inconsistent query scene"):
            validate_paired_rows(report)

    def test_invalid_metric_fails(self):
        report = synthetic_report()
        report["per_query_metrics"][0]["metrics"]["ndcg"] = float("nan")
        with self.assertRaisesRegex(ValueError, "Invalid paired metric"):
            validate_paired_rows(report)

    def test_full_analysis(self):
        result = analyze_robustness(synthetic_report(), resamples=10)
        self.assertEqual(result["validated_metric_rows"], 7200)
        self.assertEqual(len(result["contrasts"]), 240)
        self.assertEqual(len(result["opposite_profile_effects"]), 12)
        row = next(
            row
            for row in result["contrasts"]
            if row["method"] == "M6"
            and row["control"] == "M6-no-preference"
            and row["profile"] == "content-high"
            and row["metric"] == "ndcg"
            and row["k"] == 5
        )
        self.assertAlmostEqual(row["all_scenes"]["mean_delta"], 0.1)
        self.assertEqual(row["without_other_queries"]["query_count"], 27)
        self.assertEqual(row["without_other_queries"]["scene_count"], 9)
        self.assertAlmostEqual(
            result["opposite_profile_effects"][0]["all_scenes"]["mean_delta"], 0.2
        )
