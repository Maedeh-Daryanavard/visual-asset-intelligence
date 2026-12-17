"""Synthetic preference profiles for controlled evaluation."""

from visual_asset_intelligence.schemas.preferences import (
    PreferenceProfile,
)


def build_evaluation_profiles() -> dict[str, PreferenceProfile]:
    groups = {
        "color": (
            "ColorHarmony",
            "VividColor",
        ),
        "content": (
            "Content",
            "Object",
        ),
        "composition": (
            "BalancingElements",
            "RuleOfThirds",
            "Symmetry",
        ),
    }

    profiles = {}

    for group, attributes in groups.items():
        for direction, target in (
            ("high", 1.0),
            ("low", 0.0),
        ):
            profile_id = f"{group}-{direction}"

            profiles[profile_id] = PreferenceProfile(
                name=profile_id,
                preferences=[
                    {
                        "attribute_name": attribute,
                        "target": target,
                        "importance": 1.0,
                    }
                    for attribute in attributes
                ],
            )

    return profiles
