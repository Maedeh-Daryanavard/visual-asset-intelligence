"""Public report provenance and aggregate-only export tests."""

import copy
import unittest

from visual_asset_intelligence.evaluation.reporting import (
    CUTOFFS,
    METHODS,
    METRICS,
    PROFILES,
    build_public_summary,
)


def sample_reports():
    provenance = {"manifest_sha256": "manifest", "benchmark_sha256": "benchmark"}
    digests = dict.fromkeys(
        ("prediction", "comparison", "robustness", "performance"), "source"
    )
    prediction = {
        "manifest_sha256": "manifest",
        "model_name": "model",
        "model_version": "version",
        "asset_count": 872,
        "overall": {
            "sample_count": 872,
            "srcc": 0.7,
            "plcc": 0.7,
            "mae": 0.1,
            "rmse": 0.2,
        },
        "attributes": {f"attribute{i}": {"srcc": i / 20} for i in range(11)},
        "mean_attribute_srcc": 0.25,
        "scene_classification": {
            "sample_count": 834,
            "accuracy": 0.8,
            "balanced_accuracy": 0.7,
            "macro_f1": 0.7,
            "weighted_f1": 0.8,
            "labels": ["scene"],
            "confusion_matrix": [[834]],
        },
    }
    summary = []
    for k in CUTOFFS:
        variants = [(method, "") for method in METHODS[:-1]]
        variants += [
            (method, profile)
            for method in ("M6", "M6-no-preference")
            for profile in PROFILES
        ]
        for method, profile in variants:
            summary.append(
                {
                    "cohort": "paired_hybrid",
                    "query_count": 30,
                    "method": method,
                    "profile": profile,
                    "k": k,
                    "metrics": {**dict.fromkeys(METRICS, 0.6), "preference_match": 0.7},
                }
            )
    comparison = {
        "status": "passed",
        "provenance": provenance,
        "aesthetic_model": "model",
        "aesthetic_model_version": "version",
        "query_counts": {"visual": 30, "text": 20, "hybrid": 30},
        "candidate_k": 50,
        "rrf_k": 60,
        "cutoffs": CUTOFFS,
        "weights": {},
        "summary": summary,
        "query_rankings": [{"asset_id": "private-asset"}],
    }
    robustness = {
        "status": "passed",
        "provenance": provenance,
        "source_sha256": "source",
        "paired_query_count": 30,
        "validated_metric_rows": 7200,
        "contrasts": [
            {
                "method": "M6",
                "control": "M6-no-preference",
                "profile": profile,
                "metric": "preference_match",
                "k": 5,
                "all_scenes": {
                    "query_count": 30,
                    "mean_delta": 0.02,
                    "scene_macro_ci95": [0.01, 0.04],
                },
                "without_other_queries": {"mean_delta": 0.02},
            }
            for profile in PROFILES
        ],
        "opposite_profile_effects": [],
        "bootstrap_seed": 42,
        "bootstrap_resamples": 2000,
        "limitations": ["exploratory"],
    }
    performance = {
        "status": "passed",
        "provenance": provenance,
        "comparison_sha256": "source",
        "candidate_k": 50,
        "top_k": 5,
        "profile_for_M6": "color-high",
        "repeats": 5,
        "measured_queries": list(range(10)),
        "torch_threads": 4,
        "scope": "warm_serial_request_stream_in_process",
        "limitations": ["warm only"],
        "measurements": [
            {"method": method, "ranking_matches": True, "query_id": "private-query"}
            for method in METHODS
            for _ in range(50)
        ],
        "summary": {
            method: {
                "request_count": 50,
                "ranking_match_count": 50,
                "successful_requests": 50,
                "failed_requests": 0,
                "mean_ms": 50,
                "median_ms": 50,
                "p95_ms": 60,
                "p99_ms": 70,
                "throughput_rps": 20,
            }
            for method in METHODS
        },
    }
    return {
        "prediction": prediction,
        "comparison": comparison,
        "robustness": robustness,
        "performance": performance,
    }, digests


class TestReporting(unittest.TestCase):
    def test_summary_is_aggregate_only(self):
        reports, digests = sample_reports()
        result = build_public_summary(reports, digests)
        self.assertEqual(len(result["paired_quality"]), 24)
        self.assertEqual(len(result["personalized_quality_at_5"]), 6)
        self.assertEqual(result["benchmark_requests"], 300)
        self.assertNotIn("private-asset", str(result))
        self.assertNotIn("private-query", str(result))

    def test_m6_averages_profiles(self):
        reports, digests = sample_reports()
        for row in reports["comparison"]["summary"]:
            if row["method"] == "M6" and row["profile"] == "color-high":
                row["metrics"]["ndcg"] = 0.9
        result = build_public_summary(reports, digests)
        m6 = next(
            row
            for row in result["paired_quality"]
            if row["method"] == "M6" and row["k"] == 5
        )
        self.assertAlmostEqual(m6["ndcg"], 0.65)

    def test_source_mismatch_fails(self):
        reports, digests = sample_reports()
        reports["performance"]["comparison_sha256"] = "different"
        with self.assertRaisesRegex(ValueError, "provenance mismatch"):
            build_public_summary(reports, digests)

    def test_incomplete_benchmark_fails(self):
        reports, digests = sample_reports()
        reports["performance"]["measurements"].pop()
        with self.assertRaisesRegex(ValueError, "benchmark coverage"):
            build_public_summary(reports, digests)

    def test_ranking_mismatch_fails(self):
        reports, digests = sample_reports()
        reports["performance"]["measurements"][0]["ranking_matches"] = False
        with self.assertRaisesRegex(ValueError, "ranking consistency"):
            build_public_summary(reports, digests)

    def test_missing_profile_effect_fails(self):
        reports, digests = sample_reports()
        reports["robustness"]["contrasts"].pop()
        with self.assertRaisesRegex(ValueError, "Incomplete personalized"):
            build_public_summary(reports, digests)

    def test_duplicate_summary_fails(self):
        reports, digests = sample_reports()
        reports["comparison"]["summary"].append(
            copy.deepcopy(reports["comparison"]["summary"][0])
        )
        with self.assertRaisesRegex(ValueError, "Invalid paired summary"):
            build_public_summary(reports, digests)
