"""Validate the public benchmark contract and reject incomplete reports."""

import json
import tempfile
import unittest
from pathlib import Path

from frontend.evaluation_data import (
    METHOD_LABELS,
    load_evaluation_summary,
    rows_at_cutoff,
)


def sample_summary():
    """Small synthetic fixture, not a measured benchmark."""
    return {
        "status": "passed",
        "dataset": "fixture",
        "asset_count": 10,
        "scene_reference_count": 8,
        "aesthetic_model": "model",
        "aesthetic_model_version": "version",
        "query_counts": {"visual": 1, "text": 1, "hybrid": 2},
        "candidate_k": 10,
        "rrf_k": 60,
        "cutoffs": [1, 5],
        "overall_prediction": {"srcc": 0.5, "plcc": 0.5, "mae": 0.2, "rmse": 0.2},
        "attribute_prediction": {"ColorHarmony": {"srcc": 0.5, "mae": 0.2}},
        "mean_attribute_srcc": 0.5,
        "scene_classification": {
            "sample_count": 8,
            "accuracy": 0.75,
            "balanced_accuracy": 0.75,
            "macro_f1": 0.75,
            "weighted_f1": 0.75,
            "labels": ["animal", "plant"],
            "confusion_matrix": [[3, 1], [1, 3]],
        },
        "paired_quality": [
            {
                "method": method,
                "k": k,
                "ndcg": 0.5,
                "precision": 0.5,
                "recall": 0.5,
                "mean_aesthetic": 0.5,
                "scene_match": 0.5,
            }
            for k in (1, 5)
            for method in METHOD_LABELS
        ],
        "personalized_quality_at_5": [
            {
                "profile": "fixture-profile",
                "preference_match": 0.6,
                "control_preference_match": 0.5,
                "ndcg": 0.5,
                "mean_aesthetic": 0.5,
            }
        ],
        "paired_effects_at_5": [
            {
                "method": "M6",
                "control": "M6-no-preference",
                "profile": "fixture-profile",
                "metric": "preference_match",
                "delta": 0.1,
                "ci95": [0.0, 0.2],
                "without_other": 0.1,
            }
        ],
        "bootstrap_resamples": 10,
        "benchmark_scope": "warm_serial_request_stream_in_process",
        "benchmark_profile": "fixture-profile",
        "benchmark_threads": 4,
        "benchmark_requests": 12,
        "benchmark_summary": [
            {
                "method": method,
                "mean_ms": 10,
                "median_ms": 10,
                "p95_ms": 12,
                "p99_ms": 15,
                "throughput_rps": 100,
                "requests": 2,
                "ranking_matches": 2,
            }
            for method in METHOD_LABELS
        ],
        "limitations": ["Fixture only."],
    }


class DashboardEvaluationTests(unittest.TestCase):
    def read(self, data):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "summary.json"
            path.write_text(json.dumps(data), encoding="utf-8")
            return load_evaluation_summary(path)

    def test_valid_summary(self):
        report = self.read(sample_summary())
        self.assertEqual(report.asset_count, 10)
        self.assertEqual(len(rows_at_cutoff(report, 5)), 6)

    def test_invalid_cutoff(self):
        report = self.read(sample_summary())
        with self.assertRaises(ValueError):
            rows_at_cutoff(report, 9)

    def test_missing_file(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(FileNotFoundError):
                load_evaluation_summary(Path(directory) / "missing.json")

    def test_missing_quality_row(self):
        data = sample_summary()
        data["paired_quality"].pop()
        with self.assertRaises(ValueError):
            self.read(data)

    def test_duplicate_quality_row(self):
        data = sample_summary()
        data["paired_quality"].append(data["paired_quality"][0])
        with self.assertRaises(ValueError):
            self.read(data)

    def test_invalid_benchmark_count(self):
        data = sample_summary()
        data["benchmark_requests"] = 100
        with self.assertRaises(ValueError):
            self.read(data)

    def test_invalid_scene_matrix(self):
        data = sample_summary()
        data["scene_classification"]["confusion_matrix"] = [[8]]
        with self.assertRaises(ValueError):
            self.read(data)

    def test_failed_report(self):
        data = sample_summary()
        data["status"] = "failed"
        with self.assertRaises(ValueError):
            self.read(data)

    def test_nonfinite_metric(self):
        data = sample_summary()
        data["overall_prediction"]["srcc"] = float("nan")
        with self.assertRaises(ValueError):
            self.read(data)

    def test_invalid_interval(self):
        data = sample_summary()
        data["paired_effects_at_5"][0]["ci95"] = [0.2, 0.1]
        with self.assertRaises(ValueError):
            self.read(data)
