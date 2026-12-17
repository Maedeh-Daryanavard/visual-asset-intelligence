"""Tests for preference and performance evaluation."""

import pytest

pytest.importorskip("numpy")

from visual_asset_intelligence.evaluation.ground_truth import (  # noqa: E402
    GroundTruthDataset,
    GroundTruthRecord,
)
from visual_asset_intelligence.evaluation.performance_metrics import (  # noqa: E402
    calculate_performance_metrics,
)
from visual_asset_intelligence.evaluation.preference_metrics import (  # noqa: E402
    calculate_preference_metrics,
)
from visual_asset_intelligence.schemas.preferences import (  # noqa: E402
    PreferenceProfile,
)


@pytest.fixture
def dataset():
    return GroundTruthDataset(
        manifest_sha256="synthetic",
        records={
            "a": GroundTruthRecord(
                asset_id="a",
                filename="a.jpg",
                overall_score=0.8,
                attributes={"ColorHarmony": 1.0},
                scene_label="landscape",
                scene_label_source="cadb_match",
            ),
            "b": GroundTruthRecord(
                asset_id="b",
                filename="b.jpg",
                overall_score=0.5,
                attributes={"ColorHarmony": -1.0},
                scene_label="human",
                scene_label_source="cadb_match",
            ),
        },
    )


@pytest.fixture
def profile():
    return PreferenceProfile(
        name="High color harmony",
        preferences=[
            {
                "attribute_name": "ColorHarmony",
                "target": 1.0,
                "importance": 1.0,
            }
        ],
    )


def test_perfect_preference(dataset, profile):
    result = calculate_preference_metrics(["a"], dataset, profile, k=1)

    assert result.mean_preference_match == pytest.approx(1.0)


def test_opposite_preference(dataset, profile):
    result = calculate_preference_metrics(["b"], dataset, profile, k=1)

    assert result.mean_preference_match == pytest.approx(0.0)


def test_mean_preference(dataset, profile):
    result = calculate_preference_metrics(["a", "b"], dataset, profile, k=2)

    assert result.mean_preference_match == pytest.approx(0.5)


def test_empty_preference_results(dataset, profile):
    result = calculate_preference_metrics([], dataset, profile)

    assert result.mean_preference_match is None
    assert result.returned_count == 0


def test_unknown_asset(dataset, profile):
    with pytest.raises(ValueError):
        calculate_preference_metrics(["unknown"], dataset, profile)


def test_duplicate_assets(dataset, profile):
    with pytest.raises(ValueError):
        calculate_preference_metrics(["a", "a"], dataset, profile)


def test_performance_metrics():
    result = calculate_performance_metrics(
        [10.0, 20.0, 30.0],
        elapsed_seconds=0.1,
    )

    assert result.mean_ms == pytest.approx(20.0)
    assert result.median_ms == pytest.approx(20.0)
    assert result.p95_ms == pytest.approx(29.0)
    assert result.p99_ms == pytest.approx(29.8)
    assert result.throughput_rps == pytest.approx(30.0)


def test_failure_rate():
    result = calculate_performance_metrics(
        [10.0, 20.0],
        elapsed_seconds=1.0,
        failed_requests=2,
    )

    assert result.request_count == 4
    assert result.failure_rate == pytest.approx(0.5)
    assert result.throughput_rps == pytest.approx(2.0)


def test_all_requests_failed():
    result = calculate_performance_metrics(
        [],
        elapsed_seconds=1.0,
        failed_requests=3,
    )

    assert result.failure_rate == 1.0
    assert result.mean_ms is None
    assert result.throughput_rps == 0.0


@pytest.mark.parametrize(
    "latencies",
    [
        [-1.0],
        [float("nan")],
        [float("inf")],
    ],
)
def test_invalid_latencies(latencies):
    with pytest.raises(ValueError):
        calculate_performance_metrics(
            latencies,
            elapsed_seconds=1.0,
        )


@pytest.mark.parametrize(
    "elapsed",
    [0.0, -1.0, float("nan")],
)
def test_invalid_elapsed_time(elapsed):
    with pytest.raises(ValueError):
        calculate_performance_metrics(
            [10.0],
            elapsed_seconds=elapsed,
        )


def test_no_requests():
    with pytest.raises(ValueError):
        calculate_performance_metrics(
            [],
            elapsed_seconds=1.0,
        )
