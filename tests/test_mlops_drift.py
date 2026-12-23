"""Model-free drift evidence, statistics and temporal isolation checks."""

import importlib.util
import json
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

for package in ("numpy", "scipy", "sklearn"):
    if importlib.util.find_spec(package) is None:
        raise unittest.SkipTest(f"Optional evaluation dependency missing: {package}")

import test_teacher_student_benchmark as benchmark_tests  # noqa: E402

from visual_asset_intelligence.datasets.aadb import ATTRIBUTES, SCENE_LABELS  # noqa: E402
from visual_asset_intelligence.mlops.drift import (  # noqa: E402
    drift_report,
    numeric_drift,
    scene_drift,
)
from visual_asset_intelligence.mlops.drift_baseline import (  # noqa: E402
    baseline_envelope,
    build_baseline,
    read_baseline,
    write_baseline,
)
from visual_asset_intelligence.mlops.evidence import canonical_digest  # noqa: E402
from visual_asset_intelligence.mlops.telemetry import (  # noqa: E402
    InferenceEvent,
    PredictionObservation,
    TelemetryStore,
)

START = datetime(2026, 12, 23, 12, tzinfo=timezone.utc)
END = START + timedelta(hours=1)


class DriftTests(unittest.TestCase):
    def setUp(self):
        fixture = benchmark_tests.BenchmarkTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        self.fixture = fixture
        self.teacher = fixture.make_run("teacher")
        self.student = fixture.make_run("student")
        self.comparison = fixture.compare(self.teacher, self.student)
        self.comparison["comparison_sha256"] = canonical_digest(self.comparison)
        self.baseline = self.build(self.comparison)

    def build(self, comparison):
        return build_baseline(
            self.teacher,
            self.student,
            self.fixture.dataset,
            self.fixture.samples,
            comparison,
        )

    def event(self, model=0, value=0.25, when=START, version=None):
        ref = self.baseline.models[model]
        return InferenceEvent(
            observed_at=when,
            source="upload",
            requested_model=ref.model,
            model_name=ref.model_name,
            model_version=version or ref.model_version,
            outcome="inferred",
            operation_ms=20.0,
            inference_ms=15.0,
            prediction=PredictionObservation(
                overall_score=value,
                attributes=dict.fromkeys(ATTRIBUTES, value),
                scene_label=SCENE_LABELS[0],
                scene_index=0,
                scene_confidence=0.8,
            ),
        )

    def report(self, events, **kwargs):
        return drift_report(
            self.baseline,
            events,
            start=START,
            end=END,
            read_limit=100,
            min_samples=kwargs.get("min_samples", 2),
        )

    def test_baseline_replay_roundtrip_and_no_overwrite(self):
        path = self.fixture.root / "baseline.json"
        write_baseline(path, self.baseline)
        self.assertEqual(read_baseline(path), self.baseline)
        self.assertEqual(self.build(self.comparison), self.baseline)
        self.assertEqual(self.baseline.manifest_count, 4)
        self.assertEqual(self.baseline.models[0].scene_counts["plant"], 4)
        serialized = path.read_text()
        self.assertNotIn("asset_id", serialized)
        self.assertNotIn("decode_ms", serialized)
        self.assertNotIn("filename", serialized)
        self.assertNotIn(self.teacher.records[0].asset_id, serialized)
        with self.assertRaises(FileExistsError):
            write_baseline(path, self.baseline)
        tampered = baseline_envelope(self.baseline)
        tampered["baseline"]["models"][0]["features"]["overall_score"][0] = 0.0
        path.write_text(json.dumps(tampered))
        with self.assertRaisesRegex(ValueError, "fingerprint"):
            read_baseline(path)

    def test_bad_inventory_even_with_recomputed_hash(self):
        path = self.fixture.root / "invalid.json"
        tampered = baseline_envelope(self.baseline)
        tampered["baseline"]["models"][0]["scene_counts"]["plant"] = 0
        tampered["baseline_sha256"] = canonical_digest(tampered["baseline"])
        path.write_text(json.dumps(tampered))
        with self.assertRaises(ValueError):
            read_baseline(path)

    def test_comparison_replay_rejects_rehashed_alteration(self):
        changed = dict(self.comparison)
        changed.pop("comparison_sha256")
        changed["sample_count"] = 999
        changed["comparison_sha256"] = canonical_digest(changed)
        with self.assertRaisesRegex(ValueError, "replayed metrics"):
            self.build(changed)

    def test_pilot_cannot_be_reference(self):
        # Matching, valid but partial benchmark evidence.
        self.teacher = self.teacher.model_copy(
            update={"records": self.teacher.records[:2], "sample_limit": 2}
        )
        self.student = self.student.model_copy(
            update={"records": self.student.records[:2], "sample_limit": 2}
        )
        self.fixture.samples = self.fixture.samples[:2]
        comparison = self.fixture.compare(self.teacher, self.student)
        comparison["comparison_sha256"] = canonical_digest(comparison)
        with self.assertRaisesRegex(ValueError, "full-manifest"):
            self.build(comparison)

    def test_identical_and_shifted_distributions(self):
        identical = numeric_drift([0.0, 0.5, 1.0], [1.0, 0.0, 0.5], (0, 1))
        self.assertEqual(identical["ks_pvalue_descriptive"], 1.0)
        for key in (
            "ks_statistic",
            "wasserstein_native_units",
            "population_stability_index",
            "jensen_shannon_divergence_bits",
        ):
            self.assertEqual(identical[key], 0.0)
        changed = numeric_drift([0.0] * 30, [1.0] * 30, (0, 1))
        self.assertEqual(changed["ks_statistic"], 1.0)
        self.assertEqual(changed["wasserstein_native_units"], 1.0)
        self.assertEqual(changed["jensen_shannon_divergence_bits"], 1.0)
        self.assertGreater(changed["population_stability_index"], 1.0)

    def test_native_tails_and_normalized_probability_smoothing(self):
        values = [-1.1, -1.0, 0.5, 1.0, 1.1]
        result = numeric_drift(values, values * 2, (-1, 1))
        counts = result["histogram"]["reference_counts"]
        self.assertEqual((counts[0], counts[-1], counts[1], counts[-2]), (1, 1, 1, 1))
        self.assertEqual(sum(counts), len(values))
        self.assertEqual(result["population_stability_index"], 0.0)
        self.assertEqual(result["jensen_shannon_divergence_bits"], 0.0)
        with self.assertRaises(ValueError):
            numeric_drift([float("nan")], values, (-1, 1))

    def test_disjoint_scene_distributions(self):
        a = dict.fromkeys(SCENE_LABELS, 0)
        b = a.copy()
        a[SCENE_LABELS[0]] = 5
        b[SCENE_LABELS[1]] = 5
        result = scene_drift(a, b)
        self.assertEqual(result["jensen_shannon_divergence_bits"], 1.0)
        self.assertNotIn("ks_statistic", result)

    def test_checkpoint_window_cache_and_failure_isolation(self):
        teacher = self.event()
        student = self.event(model=1)
        other = self.event(version="sha256-" + "0" * 64)
        failed = InferenceEvent.model_validate(
            {
                **teacher.model_dump(),
                "outcome": "error",
                "prediction": None,
                "inference_ms": None,
            }
        )
        cached = InferenceEvent.model_validate(
            {
                **failed.model_dump(),
                "source": "registered",
                "outcome": "cache_hit",
            }
        )
        events = [
            teacher,
            teacher,
            student,
            other,
            failed,
            cached,
            self.event(when=END),
            self.event(when=START - timedelta(seconds=1)),
        ]
        report = self.report(events)
        self.assertEqual(report["window"]["rows_in_window"], 6)
        self.assertEqual(report["totals"]["fresh_inferences"], 4)
        self.assertEqual(report["totals"]["matched_inferences"], 3)
        self.assertEqual(report["totals"]["unmatched_inferences"], 1)
        self.assertEqual(report["totals"]["excluded_non_fresh_operations"], 2)
        a, b = report["by_model_version"]
        self.assertEqual(a["status"], "evaluated")
        self.assertEqual(len(a["features"]), 12)
        self.assertEqual(a["live_pipeline_equivalence"], "unverified")
        self.assertEqual(b["status"], "insufficient_samples")
        self.assertIsNone(b["features"])
        self.assertEqual(
            report["unmatched_versions"][0]["status"], "no_matching_reference"
        )
        json.dumps(report, allow_nan=False)

    def test_empty_and_reference_minimum(self):
        report = self.report([])
        self.assertEqual(report["status"], "no_evaluable_model")
        self.assertIsNone(report["by_model_version"][0]["features"])
        report = self.report([self.event()] * 5, min_samples=5)
        self.assertIsNone(report["by_model_version"][0]["features"])
        with self.assertRaises(ValueError):
            self.report([], min_samples=1)

    def test_disposable_sqlite_store_integration(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "missing" / "events.sqlite3"
            store = TelemetryStore(path)
            self.assertEqual(self.report(store.recent())["totals"]["operations"], 0)
            self.assertFalse(path.exists())
            store.append(self.event())
            store.append(self.event())
            before = path.read_bytes()
            report = self.report(store.recent())
            self.assertEqual(report["by_model_version"][0]["status"], "evaluated")
            self.assertEqual(path.read_bytes(), before)


if __name__ == "__main__":
    unittest.main()
