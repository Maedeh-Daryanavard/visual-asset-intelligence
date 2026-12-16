"""Tests for explicit user preference schemas."""

import pytest
from pydantic import ValidationError

from visual_asset_intelligence.schemas.preferences import (
    AttributePreference,
    PreferenceProfile,
)


def test_valid_preference():
    preference = AttributePreference(
        attribute_name="ColorHarmony",
        target=0.8,
        importance=0.9,
    )

    assert preference.target == 0.8
    assert preference.importance == 0.9


def test_default_preference_values():
    preference = AttributePreference(
        attribute_name="Light",
    )

    assert preference.target == 1.0
    assert preference.importance == 1.0


@pytest.mark.parametrize(
    "name",
    [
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
    ],
)
def test_supported_attributes(name):
    preference = AttributePreference(
        attribute_name=name,
    )

    assert preference.attribute_name == name


def test_unknown_attribute():
    with pytest.raises(ValidationError):
        AttributePreference(
            attribute_name="Unknown",
        )


@pytest.mark.parametrize(
    "value",
    [-0.1, 1.1, float("nan"), float("inf"), float("-inf")],
)
@pytest.mark.parametrize(
    "field",
    ["target", "importance"],
)
def test_invalid_numeric_values(value, field):
    with pytest.raises(ValidationError):
        AttributePreference(
            attribute_name="Light",
            **{field: value},
        )


def test_valid_profile():
    profile = PreferenceProfile(
        name="Color-focused",
        preferences=[
            AttributePreference(
                attribute_name="ColorHarmony",
                target=0.9,
                importance=1.0,
            ),
            AttributePreference(
                attribute_name="VividColor",
                target=0.8,
                importance=0.7,
            ),
        ],
    )

    assert len(profile.preferences) == 2


def test_duplicate_attributes():
    with pytest.raises(ValidationError):
        PreferenceProfile(
            name="Duplicate",
            preferences=[
                AttributePreference(attribute_name="Light"),
                AttributePreference(attribute_name="Light"),
            ],
        )


def test_empty_preferences():
    with pytest.raises(ValidationError):
        PreferenceProfile(
            name="Empty",
            preferences=[],
        )


def test_zero_importance_profile():
    with pytest.raises(ValidationError):
        PreferenceProfile(
            name="Zero",
            preferences=[
                AttributePreference(
                    attribute_name="Light",
                    importance=0.0,
                )
            ],
        )


def test_zero_importance_allowed_for_single_attribute():
    profile = PreferenceProfile(
        name="Mixed",
        preferences=[
            AttributePreference(
                attribute_name="Light",
                importance=0.0,
            ),
            AttributePreference(
                attribute_name="Symmetry",
                importance=1.0,
            ),
        ],
    )

    assert len(profile.preferences) == 2


@pytest.mark.parametrize("name", ["", "   ", "a" * 101])
def test_invalid_profile_name(name):
    with pytest.raises(ValidationError):
        PreferenceProfile(
            name=name,
            preferences=[AttributePreference(attribute_name="Light")],
        )


def test_unknown_preference_field():
    with pytest.raises(ValidationError):
        AttributePreference(
            attribute_name="Light",
            unknown_field=True,
        )


def test_profile_serialization():
    profile = PreferenceProfile(
        name="Test profile",
        preferences=[
            AttributePreference(
                attribute_name="Symmetry",
                target=0.8,
            )
        ],
    )

    restored = PreferenceProfile.model_validate_json(profile.model_dump_json())

    assert restored == profile
