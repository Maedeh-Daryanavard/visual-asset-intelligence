"""Offline retained-workload reporting, provenance and tamper rejection."""

import contextlib
import importlib.util
import io
import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import test_mlops_monitoring_workload as workload_tests

from scripts import check_monitoring_workload as workload
from scripts import report_monitoring_workload as reporting


@unittest.skipUnless(
    all(importlib.util.find_spec(p) for p in ("numpy", "scipy", "matplotlib")),
    "Optional evaluation dependencies unavailable",
)
class ReportingTests(unittest.TestCase):
    def setUp(self):
        fixture = workload_tests.WorkloadTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        self.fixture = fixture
        root = fixture.fixture.root
        self.args = SimpleNamespace(
            base_url="http://127.0.0.1:8000",
            directory=fixture.fixture.directory,
            baseline=fixture.fixture.baseline_path,
            policy=fixture.fixture.policy_path,
            manifest=root / "manifest.json",
            samples_per_model=2,
            selection_seed=42,
            output=root / "workload.json",
            workload=root / "workload.json",
            verify_only=False,
            output_dir=root / "report",
        )

        def counters():
            return {"recorded": len(fixture.store.recent()), "dropped": 0}

        with (
            patch.object(workload, "verify_manifest", return_value=fixture.manifest),
            patch.object(workload, "aesthetic_call", fixture.fake_aesthetic),
            patch.object(workload, "load_config", fixture.fake_models),
            patch.object(workload, "monitoring_call", fixture.fake_monitoring),
            patch(
                "visual_asset_intelligence.mlops.monitoring_runtime.process_counters",
                counters,
            ),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            workload.run(self.args)
        manifest = patch.object(
            reporting, "verify_manifest", return_value=fixture.manifest
        )
        manifest.start()
        self.addCleanup(manifest.stop)

    def test_replay_and_render_without_inference(self):
        with contextlib.redirect_stdout(io.StringIO()):
            reporting.run(self.args)
        files = {path.name for path in self.args.output_dir.iterdir()}
        self.assertEqual(files, {"report.md", "latency.png", "drift.png"})
        summary = (self.args.output_dir / "report.md").read_text(encoding="utf-8")
        self.assertIn("5 retained operations; 4 fresh predictions", summary)
        self.assertIn("finite-sample", summary)
        self.assertIn("1.00×", summary)
        self.assertNotIn(str(self.fixture.fixture.root), summary)
        self.assertNotIn("asset_id", summary)
        for name in ("latency.png", "drift.png"):
            self.assertTrue(
                (self.args.output_dir / name).read_bytes().startswith(b"\x89PNG")
            )
        with self.assertRaisesRegex(RuntimeError, "new report directory"):
            with contextlib.redirect_stdout(io.StringIO()):
                reporting.run(self.args)

    def test_snapshot_tampering_is_rejected(self):
        data = json.loads(self.args.workload.read_text())
        data["snapshot"]["performance"]["totals"]["failure_rate"] = 0.0
        self.args.workload.write_text(json.dumps(data))
        with self.assertRaisesRegex(RuntimeError, "performance replay parity"):
            reporting.replay(self.args)
        self.assertFalse(self.args.output_dir.exists())

    def test_selection_digest_tampering_is_rejected(self):
        data = json.loads(self.args.workload.read_text())
        data["selection_sha256"] = "0" * 64
        self.args.workload.write_text(json.dumps(data))
        with self.assertRaisesRegex(RuntimeError, "deterministic selection digest"):
            reporting.replay(self.args)

    def test_changed_telemetry_file_is_rejected(self):
        event = self.fixture.store.recent()[0]
        self.fixture.store.append(event)
        with self.assertRaisesRegex(RuntimeError, "unaltered telemetry file"):
            reporting.replay(self.args)

    def test_verify_only_does_not_create_output(self):
        self.args.verify_only = True
        with contextlib.redirect_stdout(io.StringIO()):
            reporting.run(self.args)
        self.assertFalse(self.args.output_dir.exists())


if __name__ == "__main__":
    unittest.main()
