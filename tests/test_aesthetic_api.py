from datetime import datetime, timezone
from io import BytesIO

import pytest
from fastapi.testclient import TestClient
from PIL import Image

pytest.importorskip("sqlalchemy")
pytest.importorskip("psycopg")
pytest.importorskip("pydantic_settings")
pytest.importorskip("python_multipart")

from visual_asset_intelligence.api import aesthetics
from visual_asset_intelligence.main import app
from visual_asset_intelligence.schemas.aesthetics import (
    AestheticPrediction,
    AttributePrediction,
    ScenePrediction,
)

ATTRIBUTE_NAMES = (
    "BalancingElements",
    "ColorHarmony",
    "Content",
    "DoF",
    "Light",
    "MotionBlur",
    "Object",
    "Repetition",
    "RuleOfThirds",
    "Symmetry",
    "VividColor",
)


@pytest.fixture
def client():
    return TestClient(app)


@pytest.fixture
def image_bytes():
    buffer = BytesIO()
    Image.new("RGB", (320, 240)).save(
        buffer,
        format="PNG",
    )
    return buffer.getvalue()


@pytest.fixture
def sample_prediction():
    return AestheticPrediction(
        asset_id="a" * 64,
        model_name="scene-aware-vit",
        model_version="test-v1",
        overall_score=0.75,
        scene=ScenePrediction(
            label="landscape",
            class_index=5,
            confidence=0.9,
        ),
        attributes=[
            AttributePrediction(
                name=name,
                score=0.5,
            )
            for name in ATTRIBUTE_NAMES
        ],
        inference_time_ms=100.0,
        predicted_at=datetime.now(timezone.utc),
    )


def test_model_info(client):
    response = client.get("/aesthetics/model-info")

    assert response.status_code == 200
    assert response.json()["num_attributes"] == 11
    assert response.json()["num_scenes"] == 10


def test_uploaded_image_prediction(
    client,
    monkeypatch,
    image_bytes,
    sample_prediction,
):
    monkeypatch.setattr(
        aesthetics,
        "predict_aesthetics",
        lambda path: sample_prediction,
    )

    response = client.post(
        "/aesthetics/predict",
        files={
            "file": (
                "sample.png",
                image_bytes,
                "image/png",
            )
        },
    )

    assert response.status_code == 200

    result = response.json()

    assert result["asset_id"] is None
    assert result["overall_score"] == pytest.approx(0.75)
    assert len(result["attributes"]) == 11


def test_unsupported_image(client):
    response = client.post(
        "/aesthetics/predict",
        files={
            "file": (
                "sample.txt",
                b"not an image",
                "text/plain",
            )
        },
    )

    assert response.status_code == 400


def test_upload_size_limit(
    client,
    monkeypatch,
    image_bytes,
):
    monkeypatch.setattr(
        aesthetics,
        "MAX_UPLOAD_BYTES",
        10,
    )

    response = client.post(
        "/aesthetics/predict",
        files={
            "file": (
                "sample.png",
                image_bytes,
                "image/png",
            )
        },
    )

    assert response.status_code == 413


def test_unavailable_model(
    client,
    monkeypatch,
    image_bytes,
):
    def unavailable(path):
        raise RuntimeError("Model unavailable")

    monkeypatch.setattr(
        aesthetics,
        "predict_aesthetics",
        unavailable,
    )

    response = client.post(
        "/aesthetics/predict",
        files={
            "file": (
                "sample.png",
                image_bytes,
                "image/png",
            )
        },
    )

    assert response.status_code == 503


def test_invalid_asset_id(client):
    response = client.get("/aesthetics/results/invalid-id")

    assert response.status_code == 422
