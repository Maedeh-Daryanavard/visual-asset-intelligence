"""Typed structured-generation contracts for trusted application schemas."""

from dataclasses import dataclass
from typing import Generic, Literal, TypeVar

from pydantic import BaseModel, ConfigDict

from visual_asset_intelligence.schemas.generation import GenerationResponse


class StrictStructuredModel(BaseModel):
    """Subclasses define the allowed result fields, types and bounds."""

    model_config = ConfigDict(
        extra="forbid", strict=True, frozen=True, allow_inf_nan=False
    )


PayloadT = TypeVar("PayloadT", bound=StrictStructuredModel)


@dataclass(frozen=True)
class TypedGenerationResult(Generic[PayloadT]):
    """Typed payload plus original response and exact envelope classification."""

    payload: PayloadT
    response: GenerationResponse
    envelope: Literal["strict_object", "single_json_fence"]
