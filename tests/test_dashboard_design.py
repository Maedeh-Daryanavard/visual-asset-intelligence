"""Offline regression tests for the redesigned dashboard."""

import tomllib
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
pytest.importorskip("requests")

from streamlit.testing.v1 import AppTest  # noqa: E402

from frontend.api_client import ApiClient, ApiError  # noqa: E402
from frontend.charts import attribute_chart, confusion_chart  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
HOME = ROOT / "frontend" / "app.py"


def test_home_live_metrics_without_decorative_asset_requests(monkeypatch):
    calls = []

    def get(self, path, **params):
        calls.append((path, params))
        if path == "/retrieval/semantic-stats":
            raise ApiError("Semantic stats temporarily unavailable")
        return {
            "/health": {"status": "ok"},
            "/retrieval/stats": {"indexed_assets": 17},
            "/aesthetics/stats": {"total_assets": 23, "coverage_percent": 50.0},
            "/recommendation/stats": {},
            "/assistant/config": {"enabled": True},
            "/rag/config": {"enabled": False},
        }[path]

    def show(self, asset_id):
        raise AssertionError("Overview must not request thumbnails")

    monkeypatch.setattr(ApiClient, "get", get)
    monkeypatch.setattr(ApiClient, "thumbnail", show)
    app = AppTest.from_file(str(HOME)).run(timeout=30)
    assert not app.exception
    values = {metric.label: metric.value for metric in app.metric}
    assert values == {
        "Registered assets": "23",
        "DINOv2 vectors": "17",
        "CLIP vectors": "—",
        "Aesthetic coverage": "50.0%",
    }
    assert calls == [
        ("/health", {}),
        ("/retrieval/stats", {}),
        ("/retrieval/semantic-stats", {}),
        ("/aesthetics/stats", {}),
        ("/recommendation/stats", {}),
        ("/assistant/config", {}),
        ("/rag/config", {}),
    ]
    assert len(app.get("page_link")) == 7
    assert [title.value for title in app.title] == ["Visual Asset Intelligence"]
    assert any("Semantic stats" in warning.value for warning in app.warning)
    assert any("Backend connected" in success.value for success in app.success)


def test_home_backend_unavailable(monkeypatch):
    calls = []

    def get(self, path, **params):
        calls.append(path)
        raise ApiError("Backend unavailable")

    monkeypatch.setattr(ApiClient, "get", get)
    app = AppTest.from_file(str(HOME)).run(timeout=30)
    assert not app.exception
    assert calls == ["/health"]
    assert all(metric.value == "—" for metric in app.metric)
    assert any("Backend unavailable" in error.value for error in app.error)
    assert any("Workspace" in heading.value for heading in app.subheader)


def contrast_ratio(first, second):
    def luminance(color):
        values = [int(color[i : i + 2], 16) / 255 for i in (1, 3, 5)]
        linear = [
            value / 12.92 if value <= 0.04045 else ((value + 0.055) / 1.055) ** 2.4
            for value in values
        ]
        return sum(
            value * weight
            for value, weight in zip(linear, (0.2126, 0.7152, 0.0722), strict=True)
        )

    low, high = sorted((luminance(first), luminance(second)))
    return (high + 0.05) / (low + 0.05)


def test_native_dark_theme_contrast():
    config = tomllib.loads(
        (ROOT / ".streamlit" / "config.toml").read_text(encoding="utf-8")
    )
    theme = config["theme"]
    assert theme["base"] == "dark"
    # Same shared theme for every page, without a separate sidebar palette.
    assert "sidebar" not in theme
    for background in ("backgroundColor", "secondaryBackgroundColor"):
        assert contrast_ratio(theme["textColor"], theme[background]) >= 7
        assert contrast_ratio(theme["primaryColor"], theme[background]) >= 4.5
    assert contrast_ratio("#10243A", theme["primaryColor"]) >= 4.5


def test_signed_attribute_chart_preserves_original_values():
    rows = [{"name": "Color", "score": -0.25}, {"name": "Content", "score": 0.6}]
    spec = attribute_chart(rows).to_dict()
    assert spec["data"]["values"] == rows
    assert spec["encoding"]["x"]["scale"]["zero"] is True
    assert spec["encoding"]["x"]["field"] == "score"


def test_confusion_chart_preserves_reference_prediction_orientation():
    spec = confusion_chart(["animal", "plant"], [[4, 2], [1, 7]]).to_dict()
    assert spec["data"]["values"] == [
        {"reference": "animal", "predicted": "animal", "count": 4},
        {"reference": "animal", "predicted": "plant", "count": 2},
        {"reference": "plant", "predicted": "animal", "count": 1},
        {"reference": "plant", "predicted": "plant", "count": 7},
    ]
    assert spec["layer"][0]["encoding"]["x"]["field"] == "predicted"
    assert spec["layer"][0]["encoding"]["y"]["field"] == "reference"


def test_aesthetic_page_keeps_prediction_and_signed_attributes(monkeypatch):
    identifier = "d" * 64
    calls = []

    def get(self, path, **params):
        calls.append(path)
        if path == "/aesthetics/model-info":
            return {
                "enabled": True,
                "checkpoints_available": True,
                "model_name": "test-model",
                "backbone": "test-backbone",
                "device": "cpu",
            }
        if path == "/aesthetics/stats":
            return {"total_assets": 1, "predicted_assets": 1, "coverage_percent": 100}
        if path == f"/aesthetics/results/{identifier}":
            return {
                "overall_score": 0.7345,
                "scene": {"label": "landscape", "confidence": 0.81},
                "inference_time_ms": 3.5,
                "attributes": [
                    {"name": f"Attribute {i}", "score": (i - 5) / 10} for i in range(11)
                ],
                "model_name": "test-model",
                "model_version": "test-version",
                "predicted_at": "2026-01-01",
            }
        raise AssertionError(path)

    def thumbnail(self, asset_id):
        raise ApiError("No fixture thumbnail")

    monkeypatch.setattr(ApiClient, "get", get)
    monkeypatch.setattr(ApiClient, "thumbnail", thumbnail)
    path = ROOT / "frontend" / "pages" / "2_Aesthetic_Intelligence.py"
    app = AppTest.from_file(str(path)).run(timeout=30)
    assert not app.exception
    app.text_input(key="aesthetic_asset").set_value(identifier).run(timeout=30)
    assert f"/aesthetics/results/{identifier}" not in calls
    next(button for button in app.button if button.label == "Load prediction").click()
    app.run(timeout=30)
    assert not app.exception
    assert calls.count(f"/aesthetics/results/{identifier}") == 1
    values = {metric.label: metric.value for metric in app.metric}
    assert values["Overall aesthetic score"] == "0.7345"
    assert values["Predicted scene"] == "Landscape"
    assert values["Scene confidence"] == "81.0%"
