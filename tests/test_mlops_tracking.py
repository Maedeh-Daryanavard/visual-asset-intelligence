"""Model-free evidence and MLflow-client contract tests."""

import copy
import hashlib
import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from visual_asset_intelligence.datasets.aadb import ATTRIBUTES, SCENE_LABELS
from visual_asset_intelligence.datasets.manifest import calculate_manifest_hash
from visual_asset_intelligence.mlops.evidence import (
    prepare_evidence,
    verify_reproduction,
)
from visual_asset_intelligence.mlops.registry import (
    DEFAULT_SCENE_CHECKPOINT,
    DEFAULT_TEACHER_CHECKPOINT,
    TEACHER_SOURCE_FILES,
    build_teacher_record,
)
from visual_asset_intelligence.mlops.tracking import (
    EXPERIMENT,
    local_locations,
    log_evidence,
    record_run,
)


class TrackingTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        for name in TEACHER_SOURCE_FILES:
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("# synthetic\n", encoding="utf-8")
        for name, content in (
            (DEFAULT_TEACHER_CHECKPOINT, b"teacher"),
            (DEFAULT_SCENE_CHECKPOINT, b"scene"),
        ):
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
        self.record = build_teacher_record(self.root)
        relative = "data/raw/images/example.jpg"
        image = self.root / relative
        image.parent.mkdir(parents=True)
        image.write_bytes(b"synthetic image")
        manifest = {
            "manifest_version": "1.0",
            "sample_size": 1,
            "split": "test",
            "source_fingerprints": {},
            "samples": [
                {
                    "asset_id": hashlib.sha256(image.read_bytes()).hexdigest(),
                    "relative_path": relative,
                    "filename": image.name,
                    "split": "test",
                    "reference_scene_label": "animal",
                }
            ],
        }
        manifest["manifest_sha256"] = calculate_manifest_hash(manifest)
        self.manifest_path = self.root / "manifest.json"
        self.manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        regression = {
            "sample_count": 1,
            "srcc": None,
            "plcc": None,
            "mae": 0.1,
            "rmse": 0.1,
            "bias": -0.1,
        }
        matrix = [[0] * len(SCENE_LABELS) for _ in SCENE_LABELS]
        matrix[0][0] = 1
        self.report = {
            "dataset": "AADB",
            "manifest_sha256": manifest["manifest_sha256"],
            "asset_count": 1,
            "database": "visual_asset_intelligence_evaluation",
            "model_name": "scene-aware-vit",
            "model_version": self.record.model_version,
            "overall": regression,
            "attributes": {name: dict(regression) for name in ATTRIBUTES},
            "mean_attribute_srcc": None,
            "valid_attribute_srcc_count": 0,
            "scene_coverage": 1.0,
            "scene_classification": {
                "sample_count": 1,
                "accuracy": 1.0,
                "balanced_accuracy": 1.0,
                "macro_f1": 0.1,
                "weighted_f1": 1.0,
                "labels": list(SCENE_LABELS),
                "confusion_matrix": matrix,
                "per_class": {"animal": {"support": 1}},
            },
        }
        self.report_path = self.root / "report.json"

    def prepare(self):
        self.report_path.write_text(json.dumps(self.report), encoding="utf-8")
        return prepare_evidence(
            self.report_path, self.manifest_path, self.root, self.record
        )

    def test_deterministic_evidence_and_no_fake_correlations(self):
        first = self.prepare()
        self.assertEqual(first, self.prepare())
        self.assertEqual(first["pipeline_provenance"], "retrospective_checkpoint_match")
        self.assertNotIn("overall.srcc", first["metrics"])
        self.assertEqual(first["metrics"]["overall.mae"], 0.1)
        self.assertEqual(first["metrics"]["scene.sample_count"], 1)
        self.assertNotIn(str(self.root), json.dumps(first))
        self.assertNotIn("example.jpg", json.dumps(first))
        self.assertNotIn("per_class", json.dumps(first))

    def test_reproduction_checks_metrics_and_undefined_values(self):
        first = self.prepare()
        second = copy.deepcopy(first)
        second["source_report_sha256"] = "0" * 64
        verify_reproduction(first, second)
        second["metrics"]["overall.mae"] = 0.2
        with self.assertRaisesRegex(ValueError, "metric mismatch"):
            verify_reproduction(first, second)
        del second["metrics"]["overall.mae"]
        with self.assertRaisesRegex(ValueError, "inventory mismatch"):
            verify_reproduction(first, second)

    def test_reject_inconsistent_reports(self):
        original = copy.deepcopy(self.report)
        for field, value in [
            ("manifest_sha256", "0" * 64),
            ("model_version", "sha256-" + "0" * 64),
            ("asset_count", 2),
            ("mean_attribute_srcc", 0.5),
            ("scene_coverage", 0.5),
            ("model_name", "other"),
            ("database", "production"),
            ("unexpected", True),
        ]:
            with self.subTest(field=field):
                self.report = copy.deepcopy(original)
                self.report[field] = value
                with self.assertRaises(ValueError):
                    self.prepare()

    def test_reject_false_class_support(self):
        matrix = self.report["scene_classification"]["confusion_matrix"]
        matrix[0][0] = 0
        matrix[1][1] = 1
        with self.assertRaisesRegex(ValueError, "support"):
            self.prepare()

    def test_reject_changed_image(self):
        (self.root / "data/raw/images/example.jpg").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "Image fingerprint"):
            self.prepare()

    def test_reject_duplicate_and_nonfinite_json(self):
        for raw in ('{"dataset":"AADB","dataset":"AADB"}', '{"x":NaN}'):
            with self.subTest(raw=raw):
                self.report_path.write_text(raw, encoding="utf-8")
                with self.assertRaises(ValueError):
                    prepare_evidence(
                        self.report_path, self.manifest_path, self.root, self.record
                    )

    def fake_client(self, artifact_uri):
        client = Mock()
        experiment = SimpleNamespace(
            experiment_id="1", lifecycle_stage="active", artifact_location=artifact_uri
        )
        client.get_experiment_by_name.return_value = None
        client.create_experiment.return_value = "1"
        client.get_experiment.return_value = experiment
        params, metrics = {}, {}
        client.create_run.return_value = SimpleNamespace(
            info=SimpleNamespace(run_id="r1")
        )
        client.log_param.side_effect = lambda _, key, value: params.update({key: value})
        client.log_metric.side_effect = lambda _, key, value, **kw: metrics.update(
            {key: value}
        )
        client.get_run.return_value = SimpleNamespace(
            data=SimpleNamespace(params=params, metrics=metrics)
        )
        client.list_artifacts.return_value = [
            SimpleNamespace(path="evidence.json", is_dir=False)
        ]
        return client

    def test_client_logs_and_checks_completion(self):
        evidence = self.prepare()
        uri, artifact = local_locations(self.root / "tracking")
        self.assertTrue(uri.startswith("sqlite:///"))
        self.assertTrue(artifact.startswith("file:"))
        client = self.fake_client(artifact)
        self.assertEqual(record_run(client, evidence, artifact, "3.test"), "r1")
        client.create_experiment.assert_called_once_with(
            EXPERIMENT, artifact_location=artifact
        )
        client.log_dict.assert_called_once_with("r1", evidence, "evidence.json")
        client.set_terminated.assert_called_once_with("r1", status="FINISHED")
        self.assertEqual(client.log_metric.call_count, len(evidence["metrics"]))

    def test_log_failure_marks_failed(self):
        evidence = self.prepare()
        _, artifact = local_locations(self.root / "tracking")
        client = self.fake_client(artifact)
        client.log_dict.side_effect = OSError("disk failure")
        with self.assertRaises(OSError):
            record_run(client, evidence, artifact, "3.test")
        client.set_terminated.assert_called_once_with("r1", status="FAILED")

    def test_unexpected_experiment_location_rejected_before_run(self):
        evidence = self.prepare()
        _, artifact = local_locations(self.root / "tracking")
        client = self.fake_client("s3://unexpected")
        with self.assertRaisesRegex(ValueError, "artifact location"):
            record_run(client, evidence, artifact, "3.test")
        client.create_run.assert_not_called()

    def test_missing_mlflow_dependency_is_actionable(self):
        evidence = self.prepare()
        with (
            patch.dict("sys.modules", {"mlflow": None}),
            self.assertRaisesRegex(RuntimeError, "optional mlops extra"),
        ):
            log_evidence(evidence, self.root / "tracking")
        self.assertFalse((self.root / "tracking").exists())

    @unittest.skipUnless(importlib.util.find_spec("mlflow"), "Optional MLflow extra")
    def test_real_sqlite_tracking(self):
        # MLflow caches SQLAlchemy engines for the process lifetime. On Windows,
        # their open SQLite handles prevent TemporaryDirectory cleanup. Keep the
        # integration work in a child process and remove the fixture after exit.
        evidence_path = self.root / "tracking_evidence.json"
        evidence_path.write_text(json.dumps(self.prepare()), encoding="utf-8")
        script = """
import json
import sys
import unittest
from pathlib import Path

from mlflow import MlflowClient
from visual_asset_intelligence.mlops.tracking import local_locations, log_evidence

check = unittest.TestCase()
evidence = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
directory = Path(sys.argv[2])
first = log_evidence(evidence, directory)
second = log_evidence(evidence, directory)
check.assertNotEqual(first, second)
uri, _ = local_locations(directory)
client = MlflowClient(tracking_uri=uri)
for run_id in (first, second):
    run = client.get_run(run_id)
    check.assertEqual(run.info.status, "FINISHED")
    check.assertEqual(run.data.metrics, evidence["metrics"])
    downloaded = client.download_artifacts(run_id, "evidence.json")
    check.assertEqual(
        json.loads(Path(downloaded).read_text(encoding="utf-8")), evidence
    )
"""
        result = subprocess.run(
            [
                sys.executable,
                "-c",
                script,
                str(evidence_path),
                str(self.root / "tracking"),
            ],
            capture_output=True,
            text=True,
            timeout=180,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()
