"""Schemas for explicit user aesthetic preferences."""

from datetime import datetime, timezone
from typing import Annotated, Literal
from uuid import UUID

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    FiniteFloat,
    StringConstraints,
    field_serializer,
    model_validator,
)

AttributeName = Literal[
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
]

UnitScore = Annotated[
    FiniteFloat,
    Field(ge=0.0, le=1.0),
]

ProfileName = Annotated[
    str,
    StringConstraints(
        strip_whitespace=True,
        min_length=1,
        max_length=100,
    ),
]


class AttributePreference(BaseModel):
    """Desired value and importance of an aesthetic attribute."""

    model_config = ConfigDict(extra="forbid")

    attribute_name: AttributeName
    target: UnitScore = 1.0
    importance: UnitScore = 1.0


class PreferenceProfile(BaseModel):
    """A collection of explicit aesthetic preferences."""

    model_config = ConfigDict(extra="forbid")

    name: ProfileName

    preferences: list[AttributePreference] = Field(
        min_length=1,
        max_length=11,
    )

    @model_validator(mode="after")
    def validate_preferences(self):
        """Require unique attributes and positive importance."""

        names = [preference.attribute_name for preference in self.preferences]

        if len(names) != len(set(names)):
            raise ValueError("Preference attributes must be unique.")

        if not any(preference.importance > 0 for preference in self.preferences):
            raise ValueError("At least one preference must have positive importance.")

        return self


class StoredPreferenceProfile(PreferenceProfile):
    """Persisted aesthetic preference profile."""

    profile_id: UUID
    created_at: datetime
    updated_at: datetime

    @field_serializer("created_at", "updated_at", when_used="json")
    def serialize_timestamp(self, value: datetime) -> str:
        """Serialize timestamps consistently in UTC."""

        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("Profile timestamps must be timezone-aware.")

        return value.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")
