"""Inspect provider registration or exercise an offline synthetic smoke test."""

import argparse
import json
from io import BytesIO

from PIL import Image

from visual_asset_intelligence.generation.config import (
    GenerationSettings,
    ModelConfig,
)
from visual_asset_intelligence.generation.errors import GenerationError
from visual_asset_intelligence.generation.image_input import ImageInput
from visual_asset_intelligence.generation.service import GenerationService
from visual_asset_intelligence.schemas.generation import (
    ChatMessage,
    GenerationOptions,
    TextGenerationRequest,
    VisionGenerationRequest,
)


def mock_smoke():
    """Exercise the contract with a synthetic image and no external model."""
    settings = GenerationSettings(
        text=ModelConfig(provider="mock", model="mock-text-v1"),
        vision=ModelConfig(provider="mock", model="mock-vision-v1"),
    )
    service = GenerationService(settings)
    try:
        options = GenerationOptions(max_output_tokens=128, output_format="json")
        text = service.generate_text(
            TextGenerationRequest(
                messages=[ChatMessage(role="user", content="Synthetic text request.")],
                options=options,
            )
        )
        buffer = BytesIO()
        Image.new("RGB", (32, 24), color="blue").save(buffer, format="PNG")
        vision = service.generate_vision(
            VisionGenerationRequest(prompt="Synthetic image request.", options=options),
            ImageInput(buffer.getvalue()),
        )
        if (
            text.provenance.kind != "mock"
            or vision.provenance.kind != "mock"
            or text.structured.get("mock") is not True
            or vision.structured.get("mock") is not True
            or vision.structured["width"] != 32
            or vision.structured["height"] != 24
        ):
            raise GenerationError("Synthetic provider contract validation failed.")
        return {
            "text": text.model_dump(mode="json"),
            "vision": vision.model_dump(mode="json"),
        }
    finally:
        service.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mock-smoke", action="store_true", help="Run explicit offline mock requests."
    )
    args = parser.parse_args()
    try:
        if args.mock_smoke:
            print(json.dumps(mock_smoke(), indent=2))
            print("OFFLINE MOCK PROVIDER CHECKS PASSED")
        else:
            service = GenerationService(GenerationSettings.from_env())
            print(service.configuration().model_dump_json(indent=2))
    except GenerationError as exc:
        parser.exit(1, f"Generation configuration/check failed: {exc}\n")


if __name__ == "__main__":
    main()
