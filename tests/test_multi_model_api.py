"""Model selection against a disposable SQLite catalog, never the real database."""

import hashlib
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image

pytest.importorskip("sqlalchemy")
pytest.importorskip("pydantic_settings")
pytest.importorskip("psycopg")
pytest.importorskip("python_multipart")

from sqlalchemy import create_engine, func, select  # noqa: E402
from sqlalchemy.orm import Session  # noqa: E402
from sqlalchemy.pool import StaticPool  # noqa: E402

from visual_asset_intelligence.api import aesthetics  # noqa: E402
from visual_asset_intelligence.database.models import (  # noqa: E402
    AestheticPredictionRecord,
    Asset,
    AttributePredictionRecord,
)
from visual_asset_intelligence.datasets.aadb import ATTRIBUTES  # noqa: E402
from visual_asset_intelligence.mlops.telemetry import TelemetryStore  # noqa: E402
from visual_asset_intelligence.schemas.aesthetics import (  # noqa: E402
    AestheticPrediction,
    AttributePrediction,
    ScenePrediction,
)
from visual_asset_intelligence.services import iaqa_runtime as runtime  # noqa: E402

VERSIONS = {
    "teacher": "sha256-" + "a" * 64,
    "student": "sha256-" + "b" * 64,
}


class FakeService:
    def __init__(self, selection, calls):
        self.selection = selection
        self.calls = calls
        self.predictor = SimpleNamespace(
            model_name=runtime.MODEL_NAMES[selection],
            model_version=VERSIONS[selection],
        )

    def predict_image(self, path):
        self.calls.append(self.selection)
        return AestheticPrediction(
            asset_id=hashlib.sha256(path.read_bytes()).hexdigest(),
            model_name=self.predictor.model_name,
            model_version=self.predictor.model_version,
            overall_score=0.8 if self.selection == "teacher" else 0.6,
            attributes=[AttributePrediction(name=n, score=0.2) for n in ATTRIBUTES],
            scene=ScenePrediction(label="landscape", class_index=5, confidence=0.9),
            inference_time_ms=12.0,
        )


@pytest.fixture
def catalog(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "data/raw/images/sample.png"
    path.parent.mkdir(parents=True)
    Image.new("RGB", (32, 24), color=(0, 100, 200)).save(path)
    asset_id = hashlib.sha256(path.read_bytes()).hexdigest()
    engine = create_engine(
        "sqlite://", poolclass=StaticPool, connect_args={"check_same_thread": False}
    )
    try:
        for cls in (Asset, AestheticPredictionRecord, AttributePredictionRecord):
            cls.__table__.create(engine)

        def session_factory():
            return Session(engine, expire_on_commit=False)

        with session_factory() as session:
            session.add(
                Asset(
                    asset_id=asset_id,
                    filename=path.name,
                    file_path=str(path),
                    file_size_bytes=path.stat().st_size,
                    width=32,
                    height=24,
                    image_format="PNG",
                    color_mode="RGB",
                    aspect_ratio=32 / 24,
                    ingested_at=datetime.now(timezone.utc),
                )
            )
            session.commit()

        checkpoints = {}
        for key in ("iaqa_checkpoint", "iaqa_student_checkpoint", "scene_checkpoint"):
            file = tmp_path / key
            file.write_bytes(b"synthetic")
            checkpoints[key] = file
        settings = SimpleNamespace(
            **checkpoints,
            iaqa_enabled=True,
            iaqa_student_enabled=True,
            iaqa_default_model="teacher",
            iaqa_device="cpu",
            iaqa_threads=4,
            iaqa_student_sha256="b" * 64,
        )
        calls = []
        slot = runtime.ModelSlot(lambda settings, model: FakeService(model, calls))
        monkeypatch.setattr(runtime, "_slot", slot)
        monkeypatch.setattr(runtime, "get_settings", lambda: settings)
        monkeypatch.setattr(aesthetics, "get_settings", lambda: settings)
        monkeypatch.setattr(aesthetics, "create_session", session_factory)
        app = FastAPI()
        app.include_router(aesthetics.router)
        with TestClient(app) as client:
            yield SimpleNamespace(
                client=client,
                path=path,
                asset_id=asset_id,
                sessions=session_factory,
                calls=calls,
                settings=settings,
            )
    finally:
        engine.dispose()


def counts(catalog):
    with catalog.sessions() as session:
        return tuple(
            session.scalar(select(func.count()).select_from(cls))
            for cls in (Asset, AestheticPredictionRecord, AttributePredictionRecord)
        )


def test_discovery_and_uploads_do_not_persist(catalog):
    client = catalog.client
    status = client.get("/aesthetics/models").json()
    assert status["default_model"] == "teacher"
    assert all(not model["model_loaded"] for model in status["models"])
    assert all(model["configured"] for model in status["models"])
    data = catalog.path.read_bytes()
    for model in ("teacher", "student", "teacher"):
        response = client.post(
            "/aesthetics/predict",
            params={"model": model},
            files={"file": ("sample.png", data, "image/png")},
        )
        assert response.status_code == 200, response.text
        result = response.json()
        assert result["asset_id"] is None
        assert result["model_version"] == VERSIONS[model]
        assert len(result["attributes"]) == 11
        info = client.get("/aesthetics/models").json()
        assert sum(entry["model_loaded"] for entry in info["models"]) == 1
        assert all(entry["loaded_model"] == model for entry in info["models"])
    assert counts(catalog) == (1, 0, 0)


def test_persistence_cache_and_exact_version_are_model_scoped(catalog):
    client = catalog.client
    predict = f"/aesthetics/predict/{catalog.asset_id}"
    results = f"/aesthetics/results/{catalog.asset_id}"
    teacher = client.post(predict)
    assert teacher.status_code == 200, teacher.text
    student = client.post(predict, params={"model": "student"})
    assert student.status_code == 200, student.text
    assert teacher.json()["model_version"] == VERSIONS["teacher"]
    assert student.json()["model_version"] == VERSIONS["student"]
    assert counts(catalog) == (1, 2, 22)
    # Repeated requests return existing rows, not a result of another model.
    for selection, original in (("teacher", teacher), ("student", student)):
        repeated = client.post(predict, params={"model": selection})
        assert repeated.status_code == 200, repeated.text
        expected = original.json()
        actual = repeated.json()
        expected.pop("predicted_at")
        actual.pop("predicted_at")
        assert actual == expected
    assert catalog.calls == ["teacher", "student"]
    assert client.get(results).json()["model_version"] == VERSIONS["teacher"]
    assert (
        client.get(results, params={"model": "student"}).json()["model_version"]
        == VERSIONS["student"]
    )
    assert (
        client.get(
            results, params={"model": "teacher", "model_version": VERSIONS["student"]}
        ).status_code
        == 404
    )
    assert (
        client.get(
            results, params={"model": "student", "model_version": VERSIONS["student"]}
        ).status_code
        == 200
    )
    # Disabled inference does not prevent explicit historical reads.
    catalog.settings.iaqa_student_enabled = False
    assert client.get(results, params={"model": "student"}).status_code == 200
    assert client.post(predict, params={"model": "student"}).status_code == 503
    assert counts(catalog) == (1, 2, 22)
    catalog.settings.iaqa_student_enabled = True
    response = client.post(predict, params={"model": "student", "force": True})
    assert response.status_code == 200, response.text
    assert counts(catalog) == (1, 3, 33)


def test_default_model_selection_and_invalid_requests(catalog):
    client = catalog.client
    data = catalog.path.read_bytes()
    for model in ("arbitrary", "../weights/private.pt"):
        response = client.post(
            "/aesthetics/predict",
            params={"model": model},
            files={"file": ("sample.png", data, "image/png")},
        )
        assert response.status_code == 422
    assert catalog.calls == []
    catalog.settings.iaqa_default_model = "student"
    response = client.post(
        "/aesthetics/predict", files={"file": ("sample.png", data, "image/png")}
    )
    assert response.status_code == 200, response.text
    assert response.json()["model_version"] == VERSIONS["student"]
    assert client.get("/aesthetics/model-info").json()["model"] == "student"
    assert counts(catalog) == (1, 0, 0)


def test_busy_and_changed_asset_rejected(catalog):
    client = catalog.client
    predict = f"/aesthetics/predict/{catalog.asset_id}"
    with runtime.acquire_iaqa_service("teacher"):
        assert client.post(predict, params={"model": "student"}).status_code == 429
    assert client.post(predict).status_code == 200
    catalog.path.write_bytes(b"changed")
    assert client.post(predict).status_code == 409
    assert counts(catalog) == (1, 1, 11)


def test_opt_in_monitoring_records_live_and_cached_operations(
    catalog, monkeypatch, tmp_path
):
    directory = tmp_path / "monitoring"
    monkeypatch.setenv("VAI_MONITORING_ENABLED", "1")
    monkeypatch.setenv("VAI_MONITORING_DIR", str(directory))
    monkeypatch.setenv("VAI_MONITORING_MAX_EVENTS", "10")
    client = catalog.client
    store = TelemetryStore(directory / "events.sqlite3")
    asset_url = f"/aesthetics/predict/{catalog.asset_id}"

    assert client.get("/aesthetics/models").status_code == 200
    assert not store.path.exists()
    uploaded = client.post(
        "/aesthetics/predict",
        params={"model": "student"},
        files={"file": ("sample.png", catalog.path.read_bytes(), "image/png")},
    )
    assert uploaded.status_code == 200, uploaded.text
    assert uploaded.json()["asset_id"] is None
    assert client.post(asset_url).status_code == 200
    assert client.post(asset_url).status_code == 200
    with runtime.acquire_iaqa_service("teacher"):
        assert client.post(asset_url, params={"model": "student"}).status_code == 429
    assert client.get(f"/aesthetics/results/{catalog.asset_id}").status_code == 200
    assert (
        client.post(
            "/aesthetics/predict", files={"file": ("bad.txt", b"bad", "text/plain")}
        ).status_code
        == 400
    )
    events = store.recent()
    assert [event.outcome for event in events] == [
        "inferred",
        "inferred",
        "cache_hit",
        "busy",
    ]
    assert [event.source for event in events] == [
        "upload",
        "registered",
        "registered",
        "registered",
    ]
    assert [event.model_version for event in events] == [
        VERSIONS["student"],
        VERSIONS["teacher"],
        VERSIONS["teacher"],
        None,
    ]
    assert events[0].inference_ms == 12.0
    assert events[1].prediction.overall_score == 0.8
    assert events[2].prediction is None
    assert events[2].inference_ms is None
    assert events[3].requested_model == "student"
    assert catalog.calls == ["student", "teacher"]
    assert counts(catalog) == (1, 1, 11)
    assert catalog.asset_id.encode() not in store.path.read_bytes()


def test_monitoring_write_failure_preserves_prediction(catalog, monkeypatch, tmp_path):
    monkeypatch.setenv("VAI_MONITORING_ENABLED", "1")
    monkeypatch.setenv("VAI_MONITORING_DIR", str(tmp_path / "monitoring"))

    def fail(_store, _event):
        raise OSError("Simulated telemetry failure.")

    monkeypatch.setattr(TelemetryStore, "append", fail)
    response = catalog.client.post(
        "/aesthetics/predict",
        files={"file": ("sample.png", catalog.path.read_bytes(), "image/png")},
    )
    assert response.status_code == 200, response.text
    assert response.json()["model_version"] == VERSIONS["teacher"]
    assert counts(catalog) == (1, 0, 0)
