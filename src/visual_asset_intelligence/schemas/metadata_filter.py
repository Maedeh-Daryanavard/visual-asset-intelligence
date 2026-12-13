"""Structured metadata filters for image retrieval."""

from typing import Literal

from pydantic import (
    BaseModel,
    Field,
    FiniteFloat,
    model_validator,
)


class MetadataFilter(BaseModel):
    """Optional constraints on image metadata."""

    min_width: int | None = Field(default=None, ge=1)
    max_width: int | None = Field(default=None, ge=1)

    min_height: int | None = Field(default=None, ge=1)
    max_height: int | None = Field(default=None, ge=1)

    image_format: (
        Literal[
            "JPEG",
            "PNG",
            "WEBP",
            "BMP",
        ]
        | None
    ) = None

    orientation: (
        Literal[
            "landscape",
            "portrait",
            "square",
        ]
        | None
    ) = None

    min_aspect_ratio: FiniteFloat | None = Field(
        default=None,
        gt=0,
    )

    max_aspect_ratio: FiniteFloat | None = Field(
        default=None,
        gt=0,
    )

    max_file_size_bytes: int | None = Field(
        default=None,
        ge=1,
    )

    @model_validator(mode="after")
    def validate_ranges(self):
        ranges = [
            ("width", self.min_width, self.max_width),
            ("height", self.min_height, self.max_height),
            (
                "aspect_ratio",
                self.min_aspect_ratio,
                self.max_aspect_ratio,
            ),
        ]

        for name, minimum, maximum in ranges:
            if minimum is not None and maximum is not None and minimum > maximum:
                raise ValueError(f"Minimum {name} cannot exceed maximum.")

        return self

    def is_active(self) -> bool:
        """Return whether any filter has been provided."""

        return bool(self.model_dump(exclude_none=True))
