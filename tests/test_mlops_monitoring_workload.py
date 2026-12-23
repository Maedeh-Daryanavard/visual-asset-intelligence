"""Model-free workload audit tests against a real disposable telemetry store."""

import contextlib
import importlib.util
import io
import json
import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import test_mlops_monitoring_api as api_tests

from scripts import check_monitoring_workload as workload
from visual_asset_intelligence.datasets.aadb import ATTRIBUTES, SCENE_LABELS
from visual_asset_intelligence.mlops.drift_baseline import write_baseline
from visual_asset_intelligence.mlops.telemetry import (
    InferenceEvent,
    ResourceObservation,
    TelemetryStore,
)
from visual_asset_intelligence.schemas.aesthetics import (
    AestheticPrediction,
    AttributePrediction,
    ScenePrediction,
)


class WorkloadTests(unittest.TestCase):
    def setUp(self):
        fixture = api_tests.MonitoringApiTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        self.fixture = fixture
        os.environ["VAI_MONITORING_RESOURCES"] = "1"
        self.store = TelemetryStore(fixture.path, 100)
        self.refs = {ref.model: ref for ref in fixture.models}
        write_baseline(fixture.baseline_path, fixture.baseline)
        self.resources = ResourceObservation(
            sample_interval_ms=200.0,
            process_cpu_time_ms=150.0,
            rss_before_mib=100.0,
            rss_after_mib=101.0,
            host_available_ram_mib=1000.0,
            host_total_ram_mib=2000.0,
            host_ram_used_percent=50.0,
        )
        self.loaded = None
        self.samples = []
        for i in range(3):
            path = fixture.root / f"{i}.jpg"
            path.write_bytes(bytes([i]))
            self.samples.append(
                {"asset_id": str(i + 4) * 64, "relative_path": str(path)}
            )
        self.manifest = {
            "manifest_sha256": fixture.baseline.manifest_sha256,
            "samples": self.samples,
        }

    def prediction(self, model):
        ref = self.refs[model]
        return AestheticPrediction(
            asset_id=None,
            overall_score=0.1,
            attributes=[
                AttributePrediction(name=name, score=0.1) for name in ATTRIBUTES
            ],
            scene=ScenePrediction(label=SCENE_LABELS[0], class_index=0, confidence=0.9),
            model_name=ref.model_name,
            model_version=ref.model_version,
            inference_time_ms=100.0,
        )

    def fresh_event(self, model, result):
        return InferenceEvent(
            observed_at=self.fixture.event_time,
            source="upload",
            requested_model=model,
            model_name=result.model_name,
            model_version=result.model_version,
            outcome="inferred",
            operation_ms=105.0,
            inference_ms=result.inference_time_ms,
            prediction=workload.expected_observation(result),
            resources=self.resources,
        )

    def fake_aesthetic(self, base, route, *, params=None, image=None):
        if route == "stats":
            return 200, {"assets": 3, "predictions": 3}
        model = params["model"]
        if model == "invalid":
            return 422, {}
        if image.suffix == ".txt":
            return 400, {}
        if image.name == "probe.jpg":
            self.store.append(
                InferenceEvent(
                    observed_at=self.fixture.event_time,
                    source="upload",
                    requested_model=model,
                    model_name=None,
                    model_version=None,
                    outcome="invalid_image",
                    operation_ms=5.0,
                    resources=self.resources,
                )
            )
            return 400, {}
        self.loaded = model
        result = self.prediction(model)
        self.store.append(self.fresh_event(model, result))
        return 200, result.model_dump(mode="json")

    def fake_models(self, base):
        return {"max_resident_models": 1}, {
            model: {
                "configured": True,
                "device": "cpu",
                "model_loaded": model == self.loaded,
                "model_version": ref.model_version if model == self.loaded else None,
            }
            for model, ref in self.refs.items()
        }

    def fake_monitoring(self, base, route, **params):
        response = self.fixture.get(route, **params)
        return response.status_code, response.json()

    def test_selection_unique_and_independent_of_manifest_order(self):
        selected = workload.select_samples(self.manifest, 2, 42)
        reversed_manifest = {"samples": list(reversed(self.samples))}
        self.assertEqual(selected, workload.select_samples(reversed_manifest, 2, 42))
        self.assertEqual(len({item["asset_id"] for item in selected}), 2)
        with self.assertRaises(RuntimeError):
            workload.select_samples(self.manifest, 4, 42)

    def test_nonlocal_upload_target_rejected(self):
        for url in (
            "https://127.0.0.1:8000",
            "http://example.org",
            "http://localhost@example.org",
            "http://user@localhost",
            "http://localhost/private",
        ):
            with self.subTest(url=url), self.assertRaises(RuntimeError):
                workload.check_loopback(url)
        workload.check_loopback("http://127.0.0.1:8000")

    def test_event_mismatch_rejected(self):
        result = self.prediction("teacher")
        event = self.fresh_event("teacher", result)
        workload.verify_prediction_event(event, "teacher", result)
        for different in (
            result.model_copy(update={"overall_score": 0.9}),
            result.model_copy(update={"inference_time_ms": 101.0}),
            result.model_copy(update={"model_version": "sha256-" + "c" * 64}),
        ):
            with self.subTest(different=different), self.assertRaises(RuntimeError):
                workload.verify_prediction_event(event, "teacher", different)

    @unittest.skipUnless(
        importlib.util.find_spec("scipy") and importlib.util.find_spec("numpy"),
        "Optional evaluation dependencies unavailable",
    )
    def test_controlled_workload_end_to_end_and_replay_rejection(self):
        args = SimpleNamespace(
            base_url="http://127.0.0.1:8000",
            directory=self.fixture.directory,
            baseline=self.fixture.baseline_path,
            policy=self.fixture.policy_path,
            manifest=self.fixture.root / "manifest.json",
            samples_per_model=2,
            selection_seed=42,
            output=self.fixture.root / "result.json",
        )

        def counters():
            return {"recorded": len(self.store.recent()), "dropped": 0}

        with (
            patch.object(workload, "verify_manifest", return_value=self.manifest),
            patch.object(workload, "aesthetic_call", self.fake_aesthetic),
            patch.object(workload, "load_config", self.fake_models),
            patch.object(workload, "monitoring_call", self.fake_monitoring),
            patch(
                "visual_asset_intelligence.mlops.monitoring_runtime.process_counters",
                counters,
            ),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            workload.run(args)
        result = json.loads(args.output.read_text())
        self.assertEqual(result["status"], "passed")
        self.assertEqual(result["fresh_inferences"], 4)
        self.assertEqual(result["prevalidation_rejections"], 2)
        self.assertEqual(result["observed_invalid_images"], 1)
        self.assertEqual(len(self.store.recent()), 5)
        self.assertNotIn("asset_id", args.output.read_text())
        snapshot = result["snapshot"]
        snapshot["performance"]["totals"]["failure_rate"] = 0.0
        with self.assertRaisesRegex(RuntimeError, "performance replay parity"):
            workload.verify_snapshot(
                snapshot,
                self.store.recent(),
                self.fixture.baseline,
                self.fixture.policy,
                2,
            )
        with self.assertRaisesRegex(RuntimeError, "fresh nonexistent"):
            workload.run(args)


if __name__ == "__main__":
    unittest.main()
