"""Model-free CPU/RAM telemetry, version-aware performance, and CLI tests."""

import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from pydantic import ValidationError
from test_mlops_telemetry import STUDENT, TEACHER, prediction

from scripts import summarize_monitoring
from visual_asset_intelligence.mlops.monitoring import (
    MonitoringSettings,
    PredictionAttempt,
    observe_prediction,
    process_counters,
)
from visual_asset_intelligence.mlops.monitoring_metrics import (
    distribution,
    performance_report,
)
from visual_asset_intelligence.mlops.resources import (
    MIB,
    ProcessSnapshot,
    ResourceProbe,
)
from visual_asset_intelligence.mlops.telemetry import (
    InferenceEvent,
    ResourceObservation,
    TelemetryStore,
)

START = datetime(2026, 12, 23, 12, tzinfo=timezone.utc)
END = START + timedelta(seconds=60)


def resources() -> ResourceObservation:
    return ResourceObservation(
        sample_interval_ms=100,
        process_cpu_time_ms=250,
        rss_before_mib=500,
        rss_after_mib=510,
        host_available_ram_mib=6000,
        host_total_ram_mib=16000,
        host_ram_used_percent=62.5,
    )


def event(
    offset,
    operation_ms,
    *,
    model="teacher",
    outcome="inferred",
    inference_ms=12.5,
    resource_sample=None,
    known_model=True,
):
    attempt = PredictionAttempt(
        "registered" if outcome == "cache_hit" else "upload", model
    )
    if known_model:
        result = prediction(model)
        result.inference_time_ms = inference_ms
        attempt.bind_model(result.model_name, result.model_version)
        if outcome in {"inferred", "cache_hit"}:
            attempt.completed(result, cache_hit=outcome == "cache_hit")
    return attempt.event(
        operation_ms,
        None if outcome in {"inferred", "cache_hit"} else outcome,
        observed_at=START + timedelta(seconds=offset),
        resources=resource_sample,
    )


class ResourceTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name) / "monitoring"
        self.store = TelemetryStore(self.directory / "events.sqlite3")
        self.env = {
            "VAI_MONITORING_ENABLED": "1",
            "VAI_MONITORING_DIR": str(self.directory),
            "VAI_MONITORING_MAX_EVENTS": "10",
            "VAI_MONITORING_RESOURCES": "1",
        }

    def test_cpu_uses_two_monotonic_samples_not_blocking_percent(self):
        process = Mock()
        process.cpu_times.return_value = SimpleNamespace(user=1.25, system=0.25)
        process.memory_info.return_value = SimpleNamespace(rss=510 * MIB)
        memory = Mock(
            return_value=SimpleNamespace(
                available=6000 * MIB, total=16000 * MIB, percent=62.5
            )
        )
        probe = ResourceProbe(process, ProcessSnapshot(10.0, 1.25, 500.0), memory)
        with patch(
            "visual_asset_intelligence.mlops.resources.perf_counter", return_value=10.1
        ):
            sampled = probe.finish()
        self.assertIsNotNone(sampled)
        self.assertAlmostEqual(sampled.sample_interval_ms, 100)
        self.assertAlmostEqual(sampled.process_cpu_time_ms, 250)
        self.assertAlmostEqual(sampled.process_cpu_percent, 250)
        self.assertEqual(sampled.rss_before_mib, 500)
        self.assertEqual(sampled.rss_after_mib, 510)
        self.assertEqual(sampled.host_available_ram_mib, 6000)
        process.cpu_percent.assert_not_called()
        memory.assert_called_once_with()

    def test_invalid_or_regressed_resource_counters(self):
        data = resources().model_dump()
        for change in (
            {"sample_interval_ms": 0.0},
            {"process_cpu_time_ms": -1.0},
            {"rss_after_mib": float("nan")},
            {"host_available_ram_mib": 16001.0},
            {"host_ram_used_percent": 101.0},
            {"sample_interval_ms": 1e-300, "process_cpu_time_ms": 1e300},
        ):
            with self.subTest(change=change), self.assertRaises(ValidationError):
                ResourceObservation.model_validate({**data, **change})
        process = Mock()
        process.cpu_times.return_value = SimpleNamespace(user=0.5, system=0.25)
        process.memory_info.return_value = SimpleNamespace(rss=MIB)
        memory = Mock(
            return_value=SimpleNamespace(available=MIB, total=2 * MIB, percent=50.0)
        )
        with patch(
            "visual_asset_intelligence.mlops.resources.perf_counter", return_value=10.1
        ):
            probe = ResourceProbe(process, ProcessSnapshot(10.0, 1.25, 500.0), memory)
            self.assertIsNone(probe.finish())

    def test_optional_psutil_import_missing(self):
        with patch.dict("sys.modules", {"psutil": None}):
            self.assertIsNone(ResourceProbe.start())

    def test_monitored_event_resources_persist_and_old_event_reads(self):
        probe = Mock()
        probe.finish.return_value = resources()
        with (
            patch.dict(os.environ, self.env),
            patch.object(ResourceProbe, "start", return_value=probe),
        ):
            with observe_prediction("upload", "teacher") as attempt:
                attempt.completed(prediction())
        probe.finish.assert_called_once_with()
        sampled = self.store.recent()[0]
        self.assertEqual(sampled.resources, resources())
        self.assertEqual(sampled.model_version, TEACHER)
        old_payload = json.loads(sampled.model_dump_json())
        del old_payload["resources"]
        old = InferenceEvent.model_validate_json(json.dumps(old_payload))
        self.assertIsNone(old.resources)
        self.store.append(old)
        self.assertIsNone(self.store.recent(1)[0].resources)

    def test_sampling_failure_keeps_success_and_resource_flag_is_optional(self):
        probe = Mock()
        probe.finish.side_effect = OSError("permission")
        before = process_counters()
        with (
            patch.dict(os.environ, self.env),
            patch.object(ResourceProbe, "start", return_value=probe),
        ):
            with observe_prediction("upload", "student") as attempt:
                attempt.completed(prediction("student"))
        with (
            patch.dict(os.environ, self.env | {"VAI_MONITORING_RESOURCES": "0"}),
            patch.object(ResourceProbe, "start") as disabled,
        ):
            with observe_prediction("upload", "student") as attempt:
                attempt.completed(prediction("student"))
        disabled.assert_not_called()
        events = self.store.recent()
        self.assertEqual(len(events), 2)
        self.assertTrue(all(e.outcome == "inferred" for e in events))
        self.assertTrue(all(e.resources is None for e in events))
        self.assertEqual(process_counters()["dropped"], before["dropped"])
        self.assertFalse(
            MonitoringSettings.from_env(
                {"VAI_MONITORING_ENABLED": "0", "VAI_MONITORING_RESOURCES": "bad"}
            ).collect_resources
        )

    def test_resource_sampling_begin_failure_is_fail_open(self):
        with (
            patch.dict(os.environ, self.env),
            patch.object(ResourceProbe, "start", side_effect=RuntimeError("test")),
        ):
            with observe_prediction("upload", "teacher") as attempt:
                attempt.completed(prediction())
        self.assertEqual(self.store.recent()[0].outcome, "inferred")
        self.assertIsNone(self.store.recent()[0].resources)


class PerformanceTests(unittest.TestCase):
    def test_window_metrics_failure_cache_and_exact_checkpoint_separation(self):
        events = [
            event(-1, 100),  # Excluded before start.
            event(0, 10, inference_ms=8, resource_sample=resources()),
            event(1, 20, outcome="cache_hit", resource_sample=resources()),
            event(2, 30, outcome="unavailable"),
            event(3, 40, model="student", inference_ms=32),
            event(4, 50, model="student", outcome="busy", known_model=False),
            event(5, 60, model=None, outcome="error", known_model=False),
            event(60, 100),  # Exclusive end.
        ]
        report = performance_report(events, start=START, end=END, read_limit=8)
        totals = report["totals"]
        self.assertEqual(totals["operations"], 6)
        self.assertEqual(totals["fresh_inferences"], 2)
        self.assertEqual(totals["cache_hits"], 1)
        self.assertEqual(totals["failed_operations"], 3)
        self.assertEqual(totals["successful_operations"], 3)
        self.assertEqual(totals["failure_rate"], 0.5)
        self.assertAlmostEqual(totals["service_error_rate"], 2 / 6)
        self.assertAlmostEqual(totals["busy_rate"], 1 / 6)
        self.assertAlmostEqual(totals["observed_operations_per_second"], 6 / 60)
        self.assertAlmostEqual(totals["observed_inferences_per_second"], 2 / 60)
        self.assertEqual(totals["inference_latency_ms"]["count"], 2)
        self.assertAlmostEqual(totals["operation_latency_ms"]["p95"], 57.5)
        self.assertAlmostEqual(totals["operation_latency_ms"]["p99"], 59.5)
        self.assertAlmostEqual(totals["inference_latency_ms"]["p95"], 30.8)
        self.assertEqual(totals["resources"]["sampled_operations"], 2)
        self.assertEqual(totals["fresh_inference_resources"]["sampled_operations"], 1)
        self.assertEqual(totals["resources"]["missing_samples"], 4)
        self.assertEqual(totals["resources"]["process_cpu_percent"]["mean"], 250.0)
        self.assertEqual(totals["cache_operation_latency_ms"]["count"], 1)
        by_version = {
            item["model_version"]: item["metrics"]
            for item in report["by_model_version"]
        }
        self.assertEqual(by_version[TEACHER]["operations"], 3)
        self.assertEqual(by_version[STUDENT]["operations"], 1)
        self.assertEqual(by_version[STUDENT]["failed_operations"], 0)
        self.assertEqual(len(report["unattributed"]), 2)
        self.assertTrue(report["window"]["read_limit_reached"])
        self.assertIsNone(report["window"]["complete_traffic_coverage"])
        self.assertNotIn("overall_score", json.dumps(report))

    def test_same_model_different_checkpoint_versions_not_merged(self):
        original = event(0, 10)
        other = original.model_copy(update={"model_version": "sha256-" + "c" * 64})
        result = performance_report(
            [original, other], start=START, end=END, read_limit=10
        )
        self.assertEqual(len(result["by_model_version"]), 2)
        self.assertFalse(result["window"]["read_limit_reached"])

    def test_empty_and_invalid_windows(self):
        summary = performance_report([], start=START, end=END, read_limit=5)
        self.assertEqual(summary["status"], "no_observed_events")
        self.assertIsNone(summary["totals"]["failure_rate"])
        self.assertIsNone(summary["totals"]["operation_latency_ms"]["p95"])
        self.assertIsNone(summary["totals"]["resources"]["coverage"])
        self.assertEqual(summary["totals"]["observed_inferences_per_second"], 0.0)
        for start, end in (
            (END, START),
            (START.replace(tzinfo=None), END),
            (START.astimezone(timezone(timedelta(hours=1))), END),
        ):
            with self.assertRaises(ValueError):
                performance_report([], start=start, end=end, read_limit=5)
        with self.assertRaises(ValueError):
            performance_report([event(0, 10)], start=START, end=END, read_limit=0)
        with self.assertRaises(ValueError):
            distribution([float("inf")])
        self.assertEqual(distribution([2.0])["p99"], 2.0)

    def test_cli_is_read_only_for_empty_store_and_reports_existing_rows(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary) / "monitoring"
            args = [
                "--directory",
                str(directory),
                "--window-minutes",
                "1",
                "--end-utc",
                END.isoformat(),
                "--limit",
                "10",
            ]
            stdout = io.StringIO()
            with redirect_stdout(stdout):
                summarize_monitoring.main(args)
            self.assertEqual(
                json.loads(stdout.getvalue())["status"], "no_observed_events"
            )
            self.assertFalse(directory.exists())
            store = TelemetryStore(directory / "events.sqlite3")
            store.append(event(0, 10, resource_sample=resources()))
            output = Path(temporary) / "summary.json"
            with redirect_stdout(io.StringIO()):
                summarize_monitoring.main([*args, "--output", str(output)])
            data = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(data["totals"]["operations"], 1)
            self.assertEqual(len(store.recent()), 1)
            with self.assertRaises(FileExistsError):
                summarize_monitoring.main([*args, "--output", str(output)])
