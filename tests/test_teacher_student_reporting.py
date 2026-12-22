"""Model-free reporting and optional real local MLflow tracking tests."""

import copy
import importlib.util
import subprocess
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

for package in ("numpy", "scipy", "sklearn", "matplotlib"):
    if importlib.util.find_spec(package) is None:
        raise unittest.SkipTest(f"Optional evaluation dependency missing: {package}")

import test_teacher_student_benchmark as fixture  # noqa: E402

from visual_asset_intelligence.evaluation.benchmark_reporting import (  # noqa: E402
    ARTIFACT_NAMES,
    PLOT_NAMES,
    generate_report,
    replay_comparison,
    scene_rows,
    verify_report_directory,
)
from visual_asset_intelligence.mlops.benchmark_tracking import (  # noqa: E402
    flatten_metrics,
    record_pair,
)
from visual_asset_intelligence.mlops.evidence import canonical_digest  # noqa: E402


class ReportTests(unittest.TestCase):
    def setUp(self):
        self.fixture = fixture.BenchmarkTests("test_replay_metrics_and_paired_tradeoff")
        self.fixture.setUp()
        # Forward the fixture's cleanup to the active unittest result.
        self.addCleanup(self._cleanup_fixture)
        self.teacher = self.fixture.make_run("teacher")
        self.student = self.fixture.make_run("student")
        self.dataset = self.fixture.dataset
        self.report = self.fixture.compare(self.teacher, self.student)
        self.report["comparison_sha256"] = canonical_digest(self.report)
        self.directory = self.fixture.root / "report"

    def _cleanup_fixture(self):
        self.assertTrue(self.fixture.doCleanups(), "Benchmark fixture cleanup failed")

    def test_exact_replay_rejects_rehashed_mutation(self):
        args = (self.teacher, self.student, self.dataset, self.fixture.samples)
        self.assertEqual(replay_comparison(self.report, *args), self.report)
        altered = copy.deepcopy(self.report)
        altered["teacher"]["quality"]["overall"]["srcc"] = 0.1
        del altered["comparison_sha256"]
        altered["comparison_sha256"] = canonical_digest(altered)
        with self.assertRaisesRegex(ValueError, "independently replayed"):
            replay_comparison(altered, *args)

    def test_undefined_metrics_remain_undefined(self):
        metrics = flatten_metrics(self.report)
        self.assertNotIn("teacher.per_reference_scene.animal.overall.srcc", metrics)
        self.assertEqual(metrics["teacher.quality.overall.mae"], 0)
        self.assertEqual(metrics["tradeoff.pipeline_mean_latency_speedup"], 2.0)
        row = next(
            row
            for row in scene_rows(self.report)
            if row["model"] == "student" and row["reference_scene"] == "animal"
        )
        self.assertIsNone(row["srcc"])
        self.assertEqual(row["sample_count"], 1)

    def generate(self):
        return generate_report(
            self.directory, self.report, self.teacher, self.student, self.dataset
        )

    def test_real_render_and_artifact_verification(self):
        index = self.generate()
        self.assertEqual(set(index["files"]), set(ARTIFACT_NAMES))
        self.assertEqual(verify_report_directory(self.directory, self.report), index)
        for name in PLOT_NAMES:
            self.assertTrue(
                (self.directory / name).read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
            )
        # Aggregate exports have no individual asset IDs.
        for name in ("comparison.json", "overall.csv", "attributes.csv", "scenes.csv"):
            self.assertNotIn("a" * 64, (self.directory / name).read_text())
        self.assertIn(
            "Undefined correlations are omitted",
            (self.directory / "summary.md").read_text(encoding="utf-8"),
        )
        with self.assertRaises(FileExistsError):
            self.generate()
        (self.directory / "attributes.csv").write_text("tampered")
        with self.assertRaisesRegex(ValueError, "fingerprint mismatch"):
            verify_report_directory(self.directory, self.report)

    def fake_plots(self, directory, *_):
        for name in PLOT_NAMES:
            (directory / name).write_bytes(b"synthetic plot")

    def fake_client(self):
        uri = "file:///synthetic"
        experiment = SimpleNamespace(
            lifecycle_stage="active", experiment_id="1", artifact_location=uri
        )
        client = Mock()
        client.get_experiment_by_name.return_value = experiment
        client.create_run.return_value = SimpleNamespace(
            info=SimpleNamespace(run_id="paired-run")
        )
        params, metrics, artifacts = {}, {}, {}
        client.log_param.side_effect = lambda _, key, value: params.update({key: value})
        client.log_metric.side_effect = lambda _, key, value, step: metrics.update(
            {key: value}
        )
        client.log_artifact.side_effect = lambda _, path: artifacts.update(
            {Path(path).name: Path(path).read_bytes()}
        )
        client.get_run.return_value = SimpleNamespace(
            data=SimpleNamespace(params=params, metrics=metrics)
        )
        client.list_artifacts.side_effect = lambda _: [
            SimpleNamespace(path=name, is_dir=False) for name in artifacts
        ]

        def download(_, name, destination):
            target = Path(destination) / name
            target.write_bytes(artifacts[name])
            return str(target)

        client.download_artifacts.side_effect = download
        return client, uri

    def test_tracking_contract_and_failure(self):
        with patch(
            "visual_asset_intelligence.evaluation.benchmark_reporting.generate_plots",
            side_effect=self.fake_plots,
        ):
            self.generate()
        client, uri = self.fake_client()
        self.assertEqual(
            record_pair(client, self.report, self.directory, uri, "synthetic"),
            "paired-run",
        )
        client.set_terminated.assert_called_with("paired-run", status="FINISHED")
        self.assertEqual(client.log_artifact.call_count, len(ARTIFACT_NAMES) + 1)

        bad, uri = self.fake_client()

        def tampered(_, name, destination):
            target = Path(destination) / name
            target.write_bytes(b"wrong")
            return str(target)

        bad.download_artifacts.side_effect = tampered
        with self.assertRaisesRegex(RuntimeError, "byte mismatch"):
            record_pair(bad, self.report, self.directory, uri, "synthetic")
        bad.set_terminated.assert_called_with("paired-run", status="FAILED")

    @unittest.skipUnless(importlib.util.find_spec("mlflow"), "MLflow not installed")
    def test_real_local_tracking(self):
        with patch(
            "visual_asset_intelligence.evaluation.benchmark_reporting.generate_plots",
            side_effect=self.fake_plots,
        ):
            self.generate()
        # Isolate the MLflow SQLite connection pool from fixture cleanup.
        script = """
import sys
import unittest
from pathlib import Path

from mlflow import MlflowClient
from visual_asset_intelligence.evaluation.benchmark_reporting import read_json
from visual_asset_intelligence.mlops.benchmark_tracking import (
    EXPERIMENT, flatten_metrics, log_pair,
)

check = unittest.TestCase()
directory = Path(sys.argv[1])
tracking = Path(sys.argv[2])
report = read_json(directory / "comparison.json")
run_id = log_pair(report, directory, tracking)
client = MlflowClient(
    tracking_uri="sqlite:///" + (tracking / "mlflow.db").as_posix()
)
run = client.get_run(run_id)
check.assertEqual(run.info.status, "FINISHED")
check.assertEqual(run.data.metrics, flatten_metrics(report))
check.assertEqual(
    client.get_experiment_by_name(EXPERIMENT).experiment_id,
    run.info.experiment_id,
)
"""
        result = subprocess.run(
            [
                sys.executable,
                "-c",
                script,
                str(self.directory),
                str(self.fixture.root / "tracking"),
            ],
            capture_output=True,
            text=True,
            timeout=180,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_no_partial_output_on_failed_plot(self):
        with (
            patch(
                "visual_asset_intelligence.evaluation.benchmark_reporting.generate_plots",
                side_effect=RuntimeError("plot failed"),
            ),
            self.assertRaisesRegex(RuntimeError, "plot failed"),
        ):
            self.generate()
        self.assertFalse(self.directory.exists())
