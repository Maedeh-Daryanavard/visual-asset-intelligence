"""Bounded local IAQA operation evidence; no image identifiers or content."""

import math
import sqlite3
from contextlib import closing
from datetime import timedelta
from pathlib import Path
from typing import Annotated, Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, model_validator

from visual_asset_intelligence.datasets.aadb import ATTRIBUTES, SCENE_LABELS

MODEL_NAMES = {
    "teacher": "scene-aware-vit",
    "student": "scene-aware-hybrid-snn",
}
ModelSelection = Literal["teacher", "student"]
ModelName = Literal["scene-aware-vit", "scene-aware-hybrid-snn"]
OperationSource = Literal["upload", "registered"]
Outcome = Literal[
    "inferred", "cache_hit", "busy", "unavailable", "invalid_image", "conflict", "error"
]
CheckpointVersion = Annotated[
    str, Field(pattern=r"^sha256-[a-f0-9]{64}$", min_length=71, max_length=71)
]
Finite = Annotated[float, Field(allow_inf_nan=False)]
Duration = Annotated[float, Field(ge=0, allow_inf_nan=False)]
DEFAULT_MAX_EVENTS = 10_000
MAX_EVENTS = 100_000
# SQLite application identifier for this private store, not the catalog or MLflow.
APPLICATION_ID = 0x56414954
SCHEMA_VERSION = 1


class TelemetryModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)


class PredictionObservation(TelemetryModel):
    """Native model outputs, deliberately not normalized or clipped."""

    overall_score: Finite
    attributes: dict[str, Finite]
    scene_label: str
    scene_index: int = Field(ge=0, lt=len(SCENE_LABELS))
    scene_confidence: Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)] | None

    @model_validator(mode="after")
    def check_inventory(self):
        if set(self.attributes) != set(ATTRIBUTES):
            raise ValueError("Unexpected attribute inventory.")
        if self.scene_label != SCENE_LABELS[self.scene_index]:
            raise ValueError("Scene label and index disagree.")
        return self


class ResourceObservation(TelemetryModel):
    """Two endpoint samples of process CPU/RSS and host memory, not peak usage."""

    sample_interval_ms: Annotated[float, Field(gt=0, allow_inf_nan=False)]
    process_cpu_time_ms: Duration
    rss_before_mib: Duration
    rss_after_mib: Duration
    host_available_ram_mib: Duration
    host_total_ram_mib: Annotated[float, Field(gt=0, allow_inf_nan=False)]
    host_ram_used_percent: Annotated[float, Field(ge=0, le=100, allow_inf_nan=False)]

    @model_validator(mode="after")
    def check_resources(self):
        if self.host_available_ram_mib > self.host_total_ram_mib:
            raise ValueError("Host available memory exceeds total memory.")
        if not math.isfinite(self.process_cpu_percent):
            raise ValueError("Non-finite process CPU percentage.")
        return self

    @property
    def process_cpu_percent(self) -> float:
        """100% represents one logical CPU fully utilized over the sample interval."""
        return 100 * (self.process_cpu_time_ms / self.sample_interval_ms)


class InferenceEvent(TelemetryModel):
    """One completed API operation after route input prevalidation."""

    schema_version: Literal[1] = SCHEMA_VERSION
    observed_at: AwareDatetime
    source: OperationSource
    requested_model: ModelSelection | None
    model_name: ModelName | None
    model_version: CheckpointVersion | None
    outcome: Outcome
    operation_ms: Duration
    inference_ms: Duration | None = None
    prediction: PredictionObservation | None = None
    resources: ResourceObservation | None = None

    @model_validator(mode="after")
    def check_contract(self):
        if self.observed_at.utcoffset() != timedelta(0):
            raise ValueError("Event timestamp must be UTC.")
        if (self.model_name is None) != (self.model_version is None):
            raise ValueError("Model name and checkpoint version must be paired.")
        if (
            self.requested_model is not None
            and self.model_name is not None
            and self.model_name != MODEL_NAMES[self.requested_model]
        ):
            raise ValueError("Requested model and observed model disagree.")
        if self.outcome == "inferred":
            if (
                self.prediction is None
                or self.inference_ms is None
                or self.model_version is None
            ):
                raise ValueError("Successful inference requires complete evidence.")
        elif self.prediction is not None or self.inference_ms is not None:
            raise ValueError("Only fresh inference may contribute predictions/latency.")
        if self.outcome == "cache_hit" and (
            self.source != "registered" or self.model_version is None
        ):
            raise ValueError("Cache hits require a known registered model identity.")
        return self


class TelemetryStoreError(ValueError):
    """Incompatible or invalid local telemetry storage."""


class TelemetryStore:
    """Independent SQLite store; short transactions and no long-lived handles."""

    def __init__(self, path: Path, max_events: int = DEFAULT_MAX_EVENTS):
        if type(max_events) is not int or not 1 <= max_events <= MAX_EVENTS:
            raise ValueError("Invalid telemetry retention count.")
        self.path = Path(path)
        self.max_events = max_events

    @staticmethod
    def _identity(connection):
        return (
            connection.execute("PRAGMA application_id").fetchone()[0],
            connection.execute("PRAGMA user_version").fetchone()[0],
        )

    @classmethod
    def _verify(cls, connection):
        if cls._identity(connection) != (APPLICATION_ID, SCHEMA_VERSION):
            raise TelemetryStoreError("Unrecognized telemetry database.")

    @classmethod
    def _initialize(cls, connection):
        identity = cls._identity(connection)
        if identity == (0, 0):
            objects = connection.execute(
                "SELECT name FROM sqlite_master WHERE name NOT LIKE 'sqlite_%' LIMIT 1"
            ).fetchone()
            if objects is not None:
                raise TelemetryStoreError("Refusing to modify existing database.")
            connection.execute(
                """
                CREATE TABLE inference_events (
                    id INTEGER PRIMARY KEY,
                    model_name TEXT,
                    model_version TEXT,
                    outcome TEXT NOT NULL,
                    payload TEXT NOT NULL
                )
                """
            )
            connection.execute(
                """
                CREATE INDEX inference_events_model
                ON inference_events(model_name, model_version, outcome, id)
                """
            )
            connection.execute(f"PRAGMA application_id = {APPLICATION_ID}")
            connection.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
        cls._verify(connection)

    def append(self, event: InferenceEvent):
        # Revalidate even a constructed/mutated Pydantic instance before storage.
        payload = event.model_dump_json()
        event = InferenceEvent.model_validate_json(payload)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.path, timeout=0.1)) as connection:
            with connection:
                connection.execute("BEGIN IMMEDIATE")
                self._initialize(connection)
                connection.execute(
                    """
                    INSERT INTO inference_events(
                        model_name, model_version, outcome, payload
                    )
                    VALUES (?, ?, ?, ?)
                    """,
                    (event.model_name, event.model_version, event.outcome, payload),
                )
                # Keep the latest configured number of committed events, by row ID.
                connection.execute(
                    """
                    DELETE FROM inference_events
                    WHERE id <= (
                        SELECT id FROM inference_events
                        ORDER BY id DESC LIMIT 1 OFFSET ?
                    )
                    """,
                    (self.max_events,),
                )

    def recent(
        self,
        limit: int = 100,
        *,
        model_name: ModelName | None = None,
        model_version: str | None = None,
        outcome: Outcome | None = None,
    ) -> list[InferenceEvent]:
        """Read a bounded committed window, oldest to newest; never create a store."""
        if type(limit) is not int or not 1 <= limit <= MAX_EVENTS:
            raise ValueError("Invalid telemetry window size.")
        if not self.path.exists():
            return []
        uri = self.path.resolve().as_uri() + "?mode=ro"
        query = """
            SELECT model_name, model_version, outcome, payload FROM inference_events
            WHERE (? IS NULL OR model_name = ?)
              AND (? IS NULL OR model_version = ?)
              AND (? IS NULL OR outcome = ?)
            ORDER BY id DESC LIMIT ?
        """
        with closing(sqlite3.connect(uri, uri=True, timeout=0.1)) as connection:
            self._verify(connection)
            rows = connection.execute(
                query,
                (
                    model_name,
                    model_name,
                    model_version,
                    model_version,
                    outcome,
                    outcome,
                    limit,
                ),
            ).fetchall()
        events = []
        for name, version, status, payload in reversed(rows):
            event = InferenceEvent.model_validate_json(payload)
            if (event.model_name, event.model_version, event.outcome) != (
                name,
                version,
                status,
            ):
                raise TelemetryStoreError("Telemetry index and payload disagree.")
            events.append(event)
        return events
