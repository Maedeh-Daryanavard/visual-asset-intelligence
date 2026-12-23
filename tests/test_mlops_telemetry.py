"""Model-free monitoring evidence and fail-open local storage tests."""

import os
import sqlite3
import tempfile
import unittest
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

from fastapi import HTTPException
from pydantic import ValidationError

from visual_asset_intelligence.datasets.aadb import ATTRIBUTES
from visual_asset_intelligence.mlops.monitoring import (
    MonitoringSettings,
    PredictionAttempt,
    observe_prediction,
    process_counters,
)
from visual_asset_intelligence.mlops.telemetry import (
    InferenceEvent,
    TelemetryStore,
    TelemetryStoreError,
)
from visual_asset_intelligence.schemas.aesthetics import (
    AestheticPrediction,
    AttributePrediction,
    ScenePrediction,
)
from visual_asset_intelligence.services.iaqa_runtime import MODEL_NAMES

TEACHER = "sha256-" + "a" * 64
STUDENT = "sha256-" + "b" * 64
ASSET = "f" * 64


def prediction(model="teacher"):
    return AestheticPrediction(
        asset_id=ASSET,
        model_name=MODEL_NAMES[model],
        model_version=TEACHER if model == "teacher" else STUDENT,
        overall_score=1.02,  # Native scores are not silently clipped.
        scene=ScenePrediction(label="plant", class_index=8, confidence=0.8),
        attributes=[AttributePrediction(name=n, score=0.25) for n in ATTRIBUTES],
        inference_time_ms=12.5,
    )


def inferred_event(model="teacher"):
    attempt = PredictionAttempt("upload", model)
    attempt.completed(prediction(model))
    return attempt.event(15.0, None)


class TelemetryTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name) / "monitoring"
        self.path = self.directory / "events.sqlite3"
        self.env = {
            "VAI_MONITORING_ENABLED": "1",
            "VAI_MONITORING_DIR": str(self.directory),
            "VAI_MONITORING_MAX_EVENTS": "3",
        }

    def test_strict_contract_and_native_scores(self):
        event = inferred_event()
        self.assertEqual(event.prediction.overall_score, 1.02)
        self.assertEqual(set(event.prediction.attributes), set(ATTRIBUTES))
        self.assertEqual(event.inference_ms, 12.5)
        self.assertNotIn(ASSET, event.model_dump_json())
        data = event.model_dump()
        for change in (
            {"inference_ms": float("inf")},
            {"operation_ms": -1},
            {"model_version": "test-version"},
            {"requested_model": "student"},
            {"model_name": None},
            {"outcome": "cache_hit"},
            {"prediction": None},
            {"observed_at": datetime.now(timezone(timedelta(hours=1)))},
            {"asset_id": ASSET},
        ):
            with self.subTest(change=change), self.assertRaises(ValidationError):
                InferenceEvent.model_validate({**data, **change})
        for change in (
            {"scene_index": 0},
            {"attributes": {"ColorHarmony": 0.2}},
            {"overall_score": float("nan")},
        ):
            with self.subTest(change=change), self.assertRaises(ValidationError):
                InferenceEvent.model_validate(
                    {**data, "prediction": {**data["prediction"], **change}}
                )

    def test_disabled_and_read_do_not_create_files(self):
        with patch.dict(os.environ, self.env | {"VAI_MONITORING_ENABLED": "0"}):
            with observe_prediction("upload", "teacher") as attempt:
                attempt.completed(prediction())
        self.assertEqual(TelemetryStore(self.path).recent(), [])
        self.assertFalse(self.directory.exists())
        self.assertFalse(
            MonitoringSettings.from_env({"VAI_MONITORING_MAX_EVENTS": "bad"}).enabled
        )

    def test_actual_sqlite_retention_and_version_filter(self):
        store = TelemetryStore(self.path, max_events=3)
        first = inferred_event()
        store.append(first)
        self.assertEqual(store.recent(), [first])
        second = inferred_event("student")
        third = inferred_event()
        fourth = inferred_event("student")
        for event in (second, third, fourth):
            store.append(event)
        # Reopen the store rather than rely on process memory.
        reopened = TelemetryStore(self.path)
        self.assertEqual(reopened.recent(), [second, third, fourth])
        self.assertEqual(reopened.recent(1), [fourth])
        self.assertEqual(
            reopened.recent(model_name=MODEL_NAMES["student"], model_version=STUDENT),
            [second, fourth],
        )
        self.assertEqual(reopened.recent(outcome="cache_hit"), [])
        with self.assertRaises(ValueError):
            reopened.recent(0)
        with self.assertRaises(ValueError):
            TelemetryStore(self.path, max_events=100_001)
        self.assertNotIn(ASSET.encode(), self.path.read_bytes())

    def test_reject_foreign_database_and_mutated_event(self):
        self.directory.mkdir()
        with closing(sqlite3.connect(self.path)) as conn:
            with conn:
                conn.execute("CREATE TABLE unrelated (value TEXT)")
        store = TelemetryStore(self.path)
        with self.assertRaises(TelemetryStoreError):
            store.append(inferred_event())
        with self.assertRaises(TelemetryStoreError):
            store.recent()
        with closing(sqlite3.connect(self.path)) as conn:
            tables = conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        self.assertEqual(tables, [("unrelated",)])
        bad = inferred_event().model_copy(update={"operation_ms": -1})
        with self.assertRaises(ValidationError):
            store.append(bad)

    def test_fresh_cache_and_busy_separation(self):
        with patch.dict(os.environ, self.env):
            with observe_prediction("registered", "teacher") as attempt:
                attempt.bind_model(MODEL_NAMES["teacher"], TEACHER)
                attempt.completed(prediction())
            with observe_prediction("registered", "teacher") as attempt:
                attempt.bind_model(MODEL_NAMES["teacher"], TEACHER)
                attempt.completed(prediction(), cache_hit=True)
            error = HTTPException(429, "private/path/or/message")
            with self.assertRaises(HTTPException) as caught:
                with observe_prediction("upload", "student"):
                    raise error
        self.assertIs(caught.exception, error)
        events = TelemetryStore(self.path).recent()
        self.assertEqual([e.outcome for e in events], ["inferred", "cache_hit", "busy"])
        self.assertEqual(events[0].model_version, TEACHER)
        self.assertIsNone(events[1].inference_ms)
        self.assertIsNone(events[1].prediction)
        self.assertIsNone(events[2].model_version)
        self.assertEqual(events[2].requested_model, "student")
        self.assertIsNone(events[2].prediction)
        self.assertNotIn("private/path", self.path.read_bytes().decode(errors="ignore"))

    def test_failure_after_identity_is_attributed_but_not_prediction(self):
        with patch.dict(os.environ, self.env):
            with self.assertRaises(HTTPException):
                with observe_prediction("registered", "student") as attempt:
                    attempt.bind_model(MODEL_NAMES["student"], STUDENT)
                    attempt.completed(prediction("student"))
                    raise HTTPException(409, "source changed")
        event = TelemetryStore(self.path).recent()[0]
        self.assertEqual(event.outcome, "conflict")
        self.assertEqual(event.model_version, STUDENT)
        self.assertIsNone(event.prediction)
        self.assertIsNone(event.inference_ms)

    def test_monitoring_failure_does_not_change_serving(self):
        before = process_counters()
        with (
            patch.dict(os.environ, self.env),
            patch.object(TelemetryStore, "append", side_effect=OSError("private")),
        ):
            with observe_prediction("upload", "teacher") as attempt:
                attempt.completed(prediction())
            error = HTTPException(503, "original")
            with self.assertRaises(HTTPException) as caught:
                with observe_prediction("upload", "teacher"):
                    raise error
        self.assertIs(caught.exception, error)
        with patch.dict(os.environ, self.env | {"VAI_MONITORING_MAX_EVENTS": "bad"}):
            with observe_prediction("upload", "teacher") as attempt:
                attempt.completed(prediction())
        after = process_counters()
        self.assertEqual(after["dropped"] - before["dropped"], 3)
        self.assertEqual(after["recorded"], before["recorded"])

    def test_default_request_keeps_observed_identity_and_rejects_mismatch(self):
        with patch.dict(os.environ, self.env):
            with observe_prediction("upload", None) as attempt:
                attempt.completed(prediction("student"))
            with observe_prediction("upload", "teacher") as attempt:
                attempt.completed(prediction("student"))
        events = TelemetryStore(self.path).recent()
        self.assertEqual(len(events), 1)
        self.assertIsNone(events[0].requested_model)
        self.assertEqual(events[0].model_version, STUDENT)

    def test_sqlite_lock_is_bounded_and_fail_open(self):
        with patch.dict(os.environ, self.env):
            store = TelemetryStore(self.path)
            store.append(inferred_event())
            before = process_counters()
            with closing(sqlite3.connect(self.path)) as connection:
                connection.execute("BEGIN EXCLUSIVE")
                try:
                    with observe_prediction("upload", "teacher") as attempt:
                        attempt.completed(prediction())
                finally:
                    connection.rollback()
        self.assertEqual(process_counters()["dropped"] - before["dropped"], 1)
        self.assertEqual(len(store.recent()), 1)
