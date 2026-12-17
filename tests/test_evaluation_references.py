"""Tests for reference relevance and evaluation profiles."""

import pytest

from visual_asset_intelligence.evaluation.ground_truth import (
    GroundTruthDataset,
    GroundTruthRecord,
)
from visual_asset_intelligence.evaluation.profiles import (
    build_evaluation_profiles,
)
from visual_asset_intelligence.evaluation.relevance import (
    build_scene_relevance,
)


@pytest.fixture
def dataset():
    records = {}

    for asset_id, scene, source in [
        ("a", "landscape", "cadb_match"),
        ("b", "landscape", "cadb_match"),
        ("c", "human", "cadb_match"),
        ("d", None, "missing"),
        ("e", "landscape", "classifier"),
    ]:
        records[asset_id] = GroundTruthRecord(
            asset_id=asset_id,
            filename=f"{asset_id}.jpg",
            overall_score=0.5,
            attributes={"Content": 0.5},
            scene_label=scene,
            scene_label_source=source,
        )

    return GroundTruthDataset(
        manifest_sha256="synthetic",
        records=records,
    )


def test_scene_relevance(dataset):
    result = build_scene_relevance(
        dataset,
        "landscape",
    )

    assert result.relevance == {
        "a": 1.0,
        "b": 1.0,
        "c": 0.0,
    }

    assert result.eligible_count == 3
    assert result.relevant_count == 2


def test_query_self_exclusion(dataset):
    result = build_scene_relevance(
        dataset,
        "landscape",
        query_asset_id="a",
    )

    assert "a" not in result.relevance
    assert result.eligible_count == 2
    assert result.relevant_count == 1
    assert result.excluded_query_count == 1


def test_include_query_asset(dataset):
    result = build_scene_relevance(
        dataset,
        "landscape",
        query_asset_id="a",
        exclude_self=False,
    )

    assert result.relevance["a"] == 1.0
    assert result.excluded_query_count == 0


def test_exclude_missing_and_classifier_labels(dataset):
    result = build_scene_relevance(
        dataset,
        "landscape",
    )

    assert "d" not in result.relevance
    assert "e" not in result.relevance
    assert result.excluded_unknown_count == 2


def test_invalid_target_scene(dataset):
    with pytest.raises(ValueError):
        build_scene_relevance(
            dataset,
            "invalid",
        )


def test_unknown_query_asset(dataset):
    with pytest.raises(ValueError):
        build_scene_relevance(
            dataset,
            "landscape",
            query_asset_id="unknown",
        )


def test_no_relevant_assets(dataset):
    result = build_scene_relevance(
        dataset,
        "animal",
    )

    assert result.relevant_count == 0
    assert result.eligible_count == 3


def test_deterministic_relevance(dataset):
    first = build_scene_relevance(
        dataset,
        "landscape",
    )

    second = build_scene_relevance(
        dataset,
        "landscape",
    )

    assert first == second


def test_profile_count():
    profiles = build_evaluation_profiles()

    assert len(profiles) == 6


@pytest.mark.parametrize(
    "group",
    ["color", "content", "composition"],
)
def test_opposing_profiles(group):
    profiles = build_evaluation_profiles()

    high = profiles[f"{group}-high"]
    low = profiles[f"{group}-low"]

    assert [item.attribute_name for item in high.preferences] == [
        item.attribute_name for item in low.preferences
    ]

    assert all(item.target == 1.0 for item in high.preferences)

    assert all(item.target == 0.0 for item in low.preferences)


def test_profile_reproducibility():
    first = build_evaluation_profiles()
    second = build_evaluation_profiles()

    assert first == second
