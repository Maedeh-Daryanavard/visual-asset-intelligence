"""Tests for explicit preference matching."""

import math

import pytest

from visual_asset_intelligence.recommendation.preference_matching import (
    calculate_preference_match,
)
from visual_asset_intelligence.schemas.preferences import (
    AttributePreference,
    PreferenceProfile,
)


def make_profile(*preferences):
    return PreferenceProfile(
        name="Test profile",
        preferences=list(preferences),
    )


def test_perfect_match():
    profile = make_profile(
        AttributePreference(
            attribute_name="Light",
            target=0.75,
        )
    )

    result = calculate_preference_match(
        {"Light": 0.5},
        profile,
    )

    assert result.score == pytest.approx(1.0)
    assert result.coverage == 1.0


def test_maximum_mismatch():
    profile = make_profile(
        AttributePreference(
            attribute_name="Light",
            target=1.0,
        )
    )

    result = calculate_preference_match(
        {"Light": -1.0},
        profile,
    )

    assert result.score == 0.0


def test_weighted_match():
    profile = make_profile(
        AttributePreference(
            attribute_name="Light",
            target=1.0,
            importance=1.0,
        ),
        AttributePreference(
            attribute_name="Symmetry",
            target=1.0,
            importance=0.5,
        ),
    )

    result = calculate_preference_match(
        {
            "Light": 1.0,
            "Symmetry": 0.0,
        },
        profile,
    )

    assert result.score == pytest.approx(2 / 3)


def test_low_target_preference():
    profile = make_profile(
        AttributePreference(
            attribute_name="VividColor",
            target=0.0,
        )
    )

    low = calculate_preference_match(
        {"VividColor": -1.0},
        profile,
    )

    high = calculate_preference_match(
        {"VividColor": 1.0},
        profile,
    )

    assert low.score > high.score


def test_strict_missing_attribute():
    profile = make_profile(
        AttributePreference(attribute_name="Light"),
        AttributePreference(attribute_name="Symmetry"),
    )

    result = calculate_preference_match(
        {"Light": 1.0},
        profile,
    )

    assert result.score is None
    assert result.coverage == 0.5
    assert result.missing_attributes == ("Symmetry",)


def test_available_only_policy():
    profile = make_profile(
        AttributePreference(attribute_name="Light"),
        AttributePreference(attribute_name="Symmetry"),
    )

    result = calculate_preference_match(
        {"Light": 1.0},
        profile,
        policy="available_only",
    )

    assert result.score == 1.0
    assert result.coverage == 0.5


@pytest.mark.parametrize(
    "policy",
    ["strict", "available_only"],
)
def test_all_attributes_missing(policy):
    profile = make_profile(AttributePreference(attribute_name="Light"))

    result = calculate_preference_match(
        {},
        profile,
        policy=policy,
    )

    assert result.score is None
    assert result.coverage == 0.0
    assert result.matched_attributes == 0


def test_zero_importance_ignored():
    profile = make_profile(
        AttributePreference(
            attribute_name="Light",
            importance=1.0,
        ),
        AttributePreference(
            attribute_name="Symmetry",
            importance=0.0,
        ),
    )

    result = calculate_preference_match(
        {"Light": 1.0},
        profile,
    )

    assert result.score == 1.0
    assert result.active_attributes == 1
    assert result.missing_attributes == ()


def test_weighted_coverage():
    profile = make_profile(
        AttributePreference(
            attribute_name="Light",
            importance=1.0,
        ),
        AttributePreference(
            attribute_name="Symmetry",
            importance=0.5,
        ),
    )

    result = calculate_preference_match(
        {"Light": 1.0},
        profile,
    )

    assert result.coverage == pytest.approx(2 / 3)


def test_contribution_consistency():
    profile = make_profile(
        AttributePreference(attribute_name="Light"),
        AttributePreference(attribute_name="Symmetry"),
    )

    result = calculate_preference_match(
        {
            "Light": 0.4,
            "Symmetry": 0.6,
        },
        profile,
    )

    total = math.fsum(item.contribution for item in result.matches)

    assert total == pytest.approx(result.score)


def test_raw_scores_preserved():
    profile = make_profile(AttributePreference(attribute_name="Light"))

    scores = {"Light": 0.6}

    result = calculate_preference_match(
        scores,
        profile,
    )

    assert result.matches[0].raw_score == 0.6
    assert result.matches[0].normalized_score == pytest.approx(0.8)
    assert scores == {"Light": 0.6}


@pytest.mark.parametrize(
    "score",
    [float("nan"), float("inf"), float("-inf")],
)
def test_invalid_scores(score):
    profile = make_profile(AttributePreference(attribute_name="Light"))

    with pytest.raises(ValueError):
        calculate_preference_match(
            {"Light": score},
            profile,
        )


def test_invalid_policy():
    profile = make_profile(AttributePreference(attribute_name="Light"))

    with pytest.raises(ValueError):
        calculate_preference_match(
            {"Light": 0.5},
            profile,
            policy="invalid",
        )


def test_unrequested_attributes_ignored():
    profile = make_profile(AttributePreference(attribute_name="Light"))

    result = calculate_preference_match(
        {
            "Light": 1.0,
            "Symmetry": 0.0,
        },
        profile,
    )

    assert result.score == 1.0
    assert len(result.matches) == 1


def test_deterministic_matching():
    profile = make_profile(AttributePreference(attribute_name="Light"))

    scores = {"Light": 0.5}

    first = calculate_preference_match(scores, profile)
    second = calculate_preference_match(scores, profile)

    assert first == second
