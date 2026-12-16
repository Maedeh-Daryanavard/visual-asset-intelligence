"""Tests for aesthetic attribute normalization."""

import pytest

from visual_asset_intelligence.recommendation.attribute_normalization import (
    ATTRIBUTE_RANGES,
    normalize_attribute_score,
    normalize_attribute_scores,
)

SIGNED_ATTRIBUTES = [
    name for name, bounds in ATTRIBUTE_RANGES.items() if bounds == (-1.0, 1.0)
]

UNIT_ATTRIBUTES = [
    name for name, bounds in ATTRIBUTE_RANGES.items() if bounds == (0.0, 1.0)
]


def test_attribute_range_count():
    assert len(ATTRIBUTE_RANGES) == 11
    assert len(SIGNED_ATTRIBUTES) == 9
    assert len(UNIT_ATTRIBUTES) == 2


@pytest.mark.parametrize("name", SIGNED_ATTRIBUTES)
@pytest.mark.parametrize(
    "raw, expected",
    [
        (-1.0, 0.0),
        (-0.5, 0.25),
        (0.0, 0.5),
        (0.5, 0.75),
        (1.0, 1.0),
    ],
)
def test_signed_normalization(name, raw, expected):
    assert normalize_attribute_score(name, raw) == pytest.approx(expected)


@pytest.mark.parametrize("name", UNIT_ATTRIBUTES)
@pytest.mark.parametrize(
    "value",
    [0.0, 0.25, 0.5, 0.75, 1.0],
)
def test_unit_normalization(name, value):
    assert normalize_attribute_score(name, value) == pytest.approx(value)


@pytest.mark.parametrize(
    "name, raw, expected",
    [
        ("Light", -2.0, 0.0),
        ("Light", 2.0, 1.0),
        ("Symmetry", -0.2, 0.0),
        ("Symmetry", 1.2, 1.0),
    ],
)
def test_out_of_range_clipping(name, raw, expected):
    assert normalize_attribute_score(name, raw) == expected


@pytest.mark.parametrize(
    "value",
    [float("nan"), float("inf"), float("-inf")],
)
def test_non_finite_scores(value):
    with pytest.raises(ValueError):
        normalize_attribute_score("Light", value)


def test_unknown_attribute():
    with pytest.raises(ValueError):
        normalize_attribute_score("Unknown", 0.5)


def test_batch_normalization():
    scores = {
        "ColorHarmony": 0.6,
        "Light": -0.4,
        "Symmetry": 0.8,
    }

    normalized = normalize_attribute_scores(scores)

    assert normalized == pytest.approx(
        {
            "ColorHarmony": 0.8,
            "Light": 0.3,
            "Symmetry": 0.8,
        }
    )


def test_original_scores_unchanged():
    scores = {"Light": -0.4}

    normalize_attribute_scores(scores)

    assert scores == {"Light": -0.4}


def test_empty_scores():
    assert normalize_attribute_scores({}) == {}


def test_partial_attributes():
    result = normalize_attribute_scores({"Repetition": 0.7})

    assert result == {"Repetition": 0.7}
