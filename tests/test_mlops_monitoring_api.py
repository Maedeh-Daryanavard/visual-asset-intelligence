"""Model-free HTTP and alert policy tests with disposable telemetry."""

import importlib.util
import json
import os
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from functools import partial
from pathlib import Path
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import ValidationError

from visual_asset_intelligence.api import monitoring as api
from visual_asset_intelligence.datasets.aadb import ATTRIBUTES, SCENE_LABELS
from visual_asset_intelligence.mlops.alert_policy import (
    MAX_POLICY_BYTES,
    AlertPolicy,
    read_policy,
)
from visual_asset_intelligence.mlops.drift_baseline import (
    FEATURES,
    DriftBaseline,
    ModelReference,
    write_baseline,
)
from visual_asset_intelligence.mlops.telemetry import (
    MODEL_NAMES,
    InferenceEvent,
    PredictionObservation,
    TelemetryStore,
)

EXAMPLE = Path("configs/monitoring_alert_policy.example.json")


class MonitoringApiTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        # Keep test events strictly before the exclusive snapshot end.
        self.event_time = datetime(2026, 1, 1, 12, tzinfo=timezone.utc)
        fixed_snapshot = patch.object(
            api,
            "snapshot",
            new=partial(api.snapshot, end=self.event_time + timedelta(seconds=1)),
        )
        fixed_snapshot.start()
        self.addCleanup(fixed_snapshot.stop)
        self.root = Path(temp.name)
        self.directory = self.root / "private-store"
        self.path = self.directory / "events.sqlite3"
        self.baseline_path = self.root / "private-reference.json"
        self.policy_path = self.root / "private-policy.json"
        self.env = {
            "VAI_MONITORING_ENABLED": "1",
            "VAI_MONITORING_DIR": str(self.directory),
            "VAI_MONITORING_MAX_EVENTS": "100",
            "VAI_MONITORING_RESOURCES": "0",
            "VAI_MONITORING_BASELINE": str(self.baseline_path),
            "VAI_MONITORING_POLICY": str(self.policy_path),
        }
        env = patch.dict(os.environ, self.env)
        env.start()
        self.addCleanup(env.stop)
        self.policy = read_policy(EXAMPLE).model_copy(
            update={
                "min_operations": 2,
                "min_fresh_inferences": 2,
                "min_resource_samples": 2,
                "min_drift_samples": 2,
            }
        )
        self.policy_path.write_text(self.policy.model_dump_json(), encoding="utf-8")
        self.models = [
            ModelReference(
                model=selection,
                model_name=name,
                model_version="sha256-" + digit * 64,
                pipeline_version="pipeline-sha256-" + digit * 64,
                evidence_sha256=digit * 64,
                sample_count=3,
                features={key: [0.0, 0.1, 0.2] for key in FEATURES},
                scene_counts={
                    label: 3 if label == SCENE_LABELS[0] else 0
                    for label in SCENE_LABELS
                },
            )
            for (selection, name), digit in zip(
                MODEL_NAMES.items(), ("a", "b"), strict=True
            )
        ]
        self.baseline = DriftBaseline(
            manifest_sha256="1" * 64,
            benchmark_code_sha256="2" * 64,
            comparison_sha256="3" * 64,
            manifest_count=3,
            models=self.models,
        )
        app = FastAPI()
        app.include_router(api.router)
        self.client = TestClient(app)
        self.addCleanup(self.client.close)

    def get(self, route, **params):
        return self.client.get(f"/monitoring/{route}", params=params)

    def append(self, outcome="inferred", latency=100.0, value=0.1, version=None):
        ref = self.models[0]
        inferred = outcome == "inferred"
        event = InferenceEvent(
            observed_at=self.event_time,
            source="upload",
            requested_model="teacher",
            model_name=ref.model_name,
            model_version=version or ref.model_version,
            outcome=outcome,
            operation_ms=latency,
            inference_ms=latency if inferred else None,
            prediction=(
                PredictionObservation(
                    overall_score=value,
                    attributes=dict.fromkeys(ATTRIBUTES, value),
                    scene_label=SCENE_LABELS[0],
                    scene_index=0,
                    scene_confidence=0.8,
                )
                if inferred
                else None
            ),
        )
        TelemetryStore(self.path, 100).append(event)

    def test_disabled_gate_ignores_invalid_inactive_configuration(self):
        os.environ["VAI_MONITORING_ENABLED"] = "0"
        os.environ["VAI_MONITORING_MAX_EVENTS"] = "bad"
        config = self.get("config")
        self.assertEqual(config.status_code, 200)
        self.assertFalse(config.json()["enabled"])
        for route in ("performance", "drift", "alerts", "snapshot"):
            self.assertEqual(self.get(route).status_code, 503)
        self.assertFalse(self.directory.exists())

    def test_config_aggregates_only(self):
        response = self.get("config")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers["Cache-Control"], "no-store")
        config = response.json()
        self.assertTrue(config["enabled"])
        self.assertEqual(config["drift_status"], "baseline_missing")
        self.assertEqual(config["alert_policy_status"], "configured")
        self.assertEqual(config["alert_policy_sha256"], self.policy.policy_sha256)
        self.assertNotIn(str(self.root), response.text)

    def test_empty_snapshot_and_no_implicit_creation(self):
        response = self.get("snapshot")
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.headers["Cache-Control"], "no-store")
        data = response.json()
        self.assertEqual(data["performance"]["status"], "no_observed_events")
        self.assertEqual(data["drift"]["status"], "baseline_missing")
        self.assertEqual(data["alerts"]["status"], "not_evaluated")
        self.assertGreater(data["alerts"]["counts"]["not_evaluated"], 0)
        self.assertTrue(all(c["value"] is None for c in data["alerts"]["checks"]))
        self.assertFalse(self.directory.exists())

    def test_bounds_and_unknown_options(self):
        for params in (
            {"limit": 0},
            {"limit": 10001},
            {"window_minutes": 0},
            {"window_minutes": 1441},
            {"directory": "path"},
            {"baseline": "path"},
            {"policy": "path"},
            {"min_samples": 1},
        ):
            with self.subTest(params=params):
                self.assertEqual(self.get("snapshot", **params).status_code, 422)
        self.assertEqual(self.client.post("/monitoring/snapshot").status_code, 405)
        self.assertFalse(self.directory.exists())

    def test_no_policy_and_invalid_policy_do_not_block_performance(self):
        del os.environ["VAI_MONITORING_POLICY"]
        self.assertEqual(self.get("alerts").json()["status"], "not_configured")
        os.environ["VAI_MONITORING_POLICY"] = str(self.root / "nonexistent.json")
        self.assertEqual(self.get("alerts").json()["status"], "invalid_policy")
        self.assertEqual(self.get("performance").status_code, 200)

    def test_real_store_latency_and_error_thresholds(self):
        for outcome in ("inferred", "inferred", "error"):
            self.append(outcome=outcome, latency=1500.0)
        before = self.path.read_bytes()
        response = self.get("snapshot")
        self.assertEqual(response.status_code, 200, response.text)
        result = response.json()
        checks = result["alerts"]["checks"]
        triggered = {item["metric"] for item in checks if item["status"] == "triggered"}
        self.assertEqual(triggered, {"service_error_rate", "inference_p95_ms"})
        self.assertEqual(result["alerts"]["status"], "triggered")
        self.assertEqual(result["performance"]["totals"]["operations"], 3)
        self.assertEqual(result["performance"]["totals"]["fresh_inferences"], 2)
        self.assertEqual(result["alerts"]["window"], result["performance"]["window"])
        self.assertEqual(self.path.read_bytes(), before)
        self.assertNotIn(str(self.root), response.text)

    def test_equal_boundary_is_not_triggered_and_missing_is_not_pass(self):
        self.append(latency=1000.0)
        self.append(latency=1000.0)
        response = self.get("alerts")
        self.assertEqual(response.status_code, 200, response.text)
        result = response.json()
        self.assertEqual(result["status"], "partially_evaluated")
        checks = {item["metric"]: item for item in result["checks"]}
        self.assertEqual(checks["inference_p95_ms"]["status"], "within_threshold")
        self.assertEqual(checks["host_ram_p95_percent"]["status"], "not_evaluated")

    @unittest.skipUnless(
        importlib.util.find_spec("scipy") and importlib.util.find_spec("numpy"),
        "Optional evaluation dependencies unavailable",
    )
    def test_drift_alerts_and_unmatched_checkpoint(self):
        write_baseline(self.baseline_path, self.baseline)
        for _ in range(3):
            self.append(value=0.9)
        self.append(value=0.9, version="sha256-" + "c" * 64)
        before = self.path.read_bytes(), self.baseline_path.read_bytes()
        response = self.get("snapshot")
        self.assertEqual(response.status_code, 200, response.text)
        data = response.json()
        perf = data["performance"]
        drift = data["drift"]["report"]
        self.assertEqual(perf["window"], drift["window"])
        self.assertEqual(data["alerts"]["window"], perf["window"])
        self.assertEqual(drift["totals"]["unmatched_inferences"], 1)
        self.assertEqual(drift["by_model_version"][1]["status"], "insufficient_samples")
        trigger = [
            c
            for c in data["alerts"]["checks"]
            if c["status"] == "triggered" and c["feature"] == "overall_score"
        ]
        self.assertEqual(len(trigger), 2)
        self.assertTrue(
            all(c["model_version"] == self.models[0].model_version for c in trigger)
        )
        self.assertTrue(
            any(
                c["reason"] == "no_matching_reference" for c in data["alerts"]["checks"]
            )
        )
        self.assertEqual(
            before, (self.path.read_bytes(), self.baseline_path.read_bytes())
        )

    def test_optional_dependencies_and_invalid_baseline(self):
        self.baseline_path.write_text("invalid", encoding="utf-8")
        with patch(
            "visual_asset_intelligence.mlops.monitoring_runtime.find_spec",
            return_value=None,
        ):
            self.assertEqual(
                self.get("drift").json()["status"], "dependency_unavailable"
            )
        with patch(
            "visual_asset_intelligence.mlops.monitoring_runtime.find_spec",
            return_value=object(),
        ):
            self.assertEqual(self.get("drift").json()["status"], "invalid_baseline")
        self.assertEqual(self.get("performance").status_code, 200)

    def test_busy_and_read_failure(self):
        self.assertTrue(api._REPORT_LOCK.acquire(blocking=False))
        try:
            self.assertEqual(self.get("snapshot").status_code, 429)
        finally:
            api._REPORT_LOCK.release()
        self.directory.mkdir()
        self.path.write_bytes(b"not sqlite")
        response = self.get("snapshot")
        self.assertEqual(response.status_code, 503)
        self.assertNotIn(str(self.root), response.text)
        self.assertEqual(self.path.read_bytes(), b"not sqlite")

    def test_policy_validation(self):
        valid = self.policy.model_dump()
        for change in (
            {"min_operations": 1},
            {"min_drift_samples": True},
            {"max_service_error_rate": 1.1},
            {"max_inference_p95_ms": -1},
            {"max_host_ram_p95_percent": 101.0},
            {"max_drift_psi": float("inf")},
            {"path": "no"},
        ):
            with self.subTest(change=change), self.assertRaises(ValidationError):
                AlertPolicy.model_validate(valid | change)
        self.policy_path.write_text(
            json.dumps(valid)[:-1] + ', "min_operations": 4}', encoding="utf-8"
        )
        with self.assertRaises(ValueError):
            read_policy(self.policy_path)
        self.policy_path.write_bytes(b" " * (MAX_POLICY_BYTES + 1))
        with self.assertRaises(ValueError):
            read_policy(self.policy_path)


if __name__ == "__main__":
    unittest.main()
