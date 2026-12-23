"""Opt-in, best-effort recording at the aesthetic prediction API boundary."""

import logging
import os
from collections.abc import Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from time import monotonic, perf_counter

from fastapi import HTTPException

from visual_asset_intelligence.mlops.resources import ResourceProbe
from visual_asset_intelligence.mlops.telemetry import (
    DEFAULT_MAX_EVENTS,
    MAX_EVENTS,
    InferenceEvent,
    ModelSelection,
    OperationSource,
    PredictionObservation,
    ResourceObservation,
    TelemetryStore,
)
from visual_asset_intelligence.schemas.aesthetics import AestheticPrediction

logger = logging.getLogger(__name__)
DEFAULT_MONITORING_DIR = Path("outputs/mlops/monitoring")
_STATUS_LOCK = Lock()
_recorded = 0
_dropped = 0
_last_warning: float | None = None


@dataclass(frozen=True)
class MonitoringSettings:
    enabled: bool
    directory: Path
    max_events: int
    collect_resources: bool = True

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None):
        env = os.environ if environ is None else environ
        active = env.get("VAI_MONITORING_ENABLED", "0")
        if active not in {"0", "1"}:
            raise ValueError("Expected 0 or 1 for monitoring flag.")
        if active == "0":
            # Other monitoring settings are inactive and cannot break serving.
            return cls(False, DEFAULT_MONITORING_DIR, DEFAULT_MAX_EVENTS, False)
        directory = env.get("VAI_MONITORING_DIR", str(DEFAULT_MONITORING_DIR))
        if not directory.strip():
            raise ValueError("Invalid monitoring directory.")
        count = int(env.get("VAI_MONITORING_MAX_EVENTS", str(DEFAULT_MAX_EVENTS)))
        if not 1 <= count <= MAX_EVENTS:
            raise ValueError("Invalid monitoring retention count.")
        resources = env.get("VAI_MONITORING_RESOURCES", "1")
        if resources not in {"0", "1"}:
            raise ValueError("Expected 0 or 1 for resource collection flag.")
        return cls(True, Path(directory), count, resources == "1")

    def store(self):
        return TelemetryStore(self.directory / "events.sqlite3", self.max_events)


def process_counters() -> dict[str, int]:
    """Process-local recording health; not a persistent count of events."""
    with _STATUS_LOCK:
        return {"recorded": _recorded, "dropped": _dropped}


def _record_drop():
    global _dropped, _last_warning
    with _STATUS_LOCK:
        _dropped += 1
        now = monotonic()
        warn = _last_warning is None or now - _last_warning >= 60
        if warn:
            _last_warning = now
    if warn:
        # Never log model input, paths, exception messages or response payloads.
        logger.warning("IAQA monitoring event dropped; inspect local configuration.")


@dataclass
class PredictionAttempt:
    """Temporary state for one operation, finalized after exiting the serving lease."""

    source: OperationSource
    requested_model: ModelSelection | None
    model_name: str | None = None
    model_version: str | None = None
    result: AestheticPrediction | None = None
    cache_hit: bool = False

    def bind_model(self, name: str, version: str):
        self.model_name, self.model_version = name, version

    def completed(self, result: AestheticPrediction, *, cache_hit: bool = False):
        self.result = result
        self.cache_hit = cache_hit

    def event(
        self,
        operation_ms: float,
        failure: str | None,
        *,
        observed_at: datetime | None = None,
        resources: ResourceObservation | None = None,
    ) -> InferenceEvent:
        identity = (self.model_name, self.model_version)
        observation = None
        inference_ms = None
        if failure is not None:
            outcome = failure
        else:
            result = self.result
            if result is None:
                raise ValueError("Operation ended without a prediction result.")
            observed = (result.model_name, result.model_version)
            if identity != (None, None) and observed != identity:
                raise ValueError("Prediction and acquired identity disagree.")
            identity = observed
            outcome = "cache_hit" if self.cache_hit else "inferred"
            if not self.cache_hit:
                attributes = {item.name: item.score for item in result.attributes}
                if len(result.attributes) != len(attributes):
                    raise ValueError("Duplicate attribute predictions.")
                observation = PredictionObservation(
                    overall_score=result.overall_score,
                    attributes=attributes,
                    scene_label=result.scene.label,
                    scene_index=result.scene.class_index,
                    scene_confidence=result.scene.confidence,
                )
                inference_ms = result.inference_time_ms
        return InferenceEvent(
            observed_at=observed_at or datetime.now(timezone.utc),
            source=self.source,
            requested_model=self.requested_model,
            model_name=identity[0],
            model_version=identity[1],
            outcome=outcome,
            operation_ms=operation_ms,
            inference_ms=inference_ms,
            prediction=observation,
            resources=resources,
        )


def _failure(exc: BaseException) -> str:
    if isinstance(exc, HTTPException):
        return {
            400: "invalid_image",
            409: "conflict",
            429: "busy",
            503: "unavailable",
        }.get(exc.status_code, "error")
    return "error"


@contextmanager
def observe_prediction(source: OperationSource, model: ModelSelection | None):
    """Preserve the original response/error even if telemetry cannot be written."""
    global _recorded
    attempt = PredictionAttempt(source, model)
    try:
        settings = MonitoringSettings.from_env()
    except Exception:
        _record_drop()
        settings = None
    if settings is None or not settings.enabled:
        yield attempt
        return

    probe = None
    if settings.collect_resources:
        try:
            probe = ResourceProbe.start()
        except Exception:
            pass
    start = perf_counter()
    failure = None
    try:
        yield attempt
    except BaseException as exc:
        failure = _failure(exc)
        raise
    finally:
        try:
            elapsed_ms = (perf_counter() - start) * 1000
            observed_at = datetime.now(timezone.utc)
            resources = None
            if probe is not None:
                try:
                    resources = probe.finish()
                except Exception:
                    pass
            event = attempt.event(
                elapsed_ms, failure, observed_at=observed_at, resources=resources
            )
            settings.store().append(event)
            with _STATUS_LOCK:
                _recorded += 1
        except Exception:
            _record_drop()
