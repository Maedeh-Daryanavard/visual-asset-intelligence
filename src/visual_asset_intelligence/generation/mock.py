"""Deterministic, explicitly synthetic adapters for offline development."""

import json

from visual_asset_intelligence.generation.image_input import ImageInput
from visual_asset_intelligence.generation.providers import (
    ProviderRegistry,
    TextProvider,
    VisionProvider,
)
from visual_asset_intelligence.schemas.generation import (
    ProviderOutput,
    TextGenerationRequest,
    VisionGenerationRequest,
)


class MockTextProvider(TextProvider):
    """Return a synthetic placeholder, never a purported model inference."""

    def generate(
        self, request: TextGenerationRequest, *, timeout_seconds: float
    ) -> ProviderOutput:
        message = "Synthetic mock response; no language model was executed."
        if request.options.output_format == "json":
            message = json.dumps(
                {"mock": True, "task": "text", "message": message},
                sort_keys=True,
            )
        return ProviderOutput(text=message)


class MockVisionProvider(VisionProvider):
    """Return measured dimensions and a synthetic placeholder, not a caption."""

    def generate(
        self,
        request: VisionGenerationRequest,
        image: ImageInput,
        *,
        timeout_seconds: float,
    ) -> ProviderOutput:
        message = "Synthetic mock response; no image understanding was performed."
        if request.options.output_format == "json":
            message = json.dumps(
                {
                    "mock": True,
                    "task": "vision",
                    "message": message,
                    "width": image.width,
                    "height": image.height,
                },
                sort_keys=True,
            )
        return ProviderOutput(text=message)


def default_registry() -> ProviderRegistry:
    """Only deterministic adapters ship in the foundation step."""
    registry = ProviderRegistry()
    registry.register_text("mock", "mock", lambda config: MockTextProvider())
    registry.register_vision("mock", "mock", lambda config: MockVisionProvider())
    return registry
