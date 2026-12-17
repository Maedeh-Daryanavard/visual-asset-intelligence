"""Offline smoke test of the Streamlit evaluation page using the published report."""

from pathlib import Path

import pytest

pytest.importorskip("streamlit")
pytest.importorskip("requests")

from streamlit.testing.v1 import AppTest  # noqa: E402

from frontend.evaluation_data import load_evaluation_summary  # noqa: E402


def test_evaluation_dashboard():
    report = load_evaluation_summary()
    page = (
        Path(__file__).resolve().parents[1]
        / "frontend"
        / "pages"
        / "5_Evaluation_Analytics.py"
    )
    app = AppTest.from_file(str(page))
    app.run(timeout=30)
    assert not app.exception
    values = {metric.label: metric.value for metric in app.metric}
    assert int(str(values["Evaluation images"]).replace(",", "")) == report.asset_count
    assert "Ranking consistency" in values

    cutoff = next(
        widget for widget in app.selectbox if widget.label == "Evaluation cutoff K"
    )
    cutoff.select(report.cutoffs[-1]).run(timeout=30)
    assert not app.exception
