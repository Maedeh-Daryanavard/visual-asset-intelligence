"""Portable generation validation without model dependencies."""

import unittest
from io import BytesIO
from unittest.mock import patch

from PIL import Image
from pydantic import ValidationError

from visual_asset_intelligence.generation.errors import InvalidImageInputError
from visual_asset_intelligence.generation.image_input import ImageInput
from visual_asset_intelligence.schemas.generation import (
    GenerationOptions,
    TextGenerationRequest,
    VisionGenerationRequest,
)


def image_bytes(format_name="PNG"):
    buffer = BytesIO()
    Image.new("RGB", (12, 8)).save(buffer, format=format_name)
    return buffer.getvalue()


class GenerationSchemaTests(unittest.TestCase):
    def test_text_request(self):
        request = TextGenerationRequest(
            messages=[
                {"role": "system", "content": "Answer briefly."},
                {"role": "user", "content": " Describe color. "},
            ]
        )
        self.assertEqual(request.messages[-1].content, "Describe color.")
        self.assertEqual(request.options.max_output_tokens, 128)

    def test_invalid_messages(self):
        cases = [
            [],
            [{"role": "assistant", "content": "Hello"}],
            [{"role": "user", "content": "  "}],
            [{"role": "tool", "content": "Hello"}],
            [{"role": "user", "content": "x" * 4097}],
            [
                {"role": "user", "content": "Hello"},
                {"role": "system", "content": "Wrong position"},
                {"role": "user", "content": "Hello"},
            ],
            [{"role": "user", "content": "x" * 4096}] * 5,
            [{"role": "user", "content": "x"}] * 17,
        ]
        for messages in cases:
            with self.subTest(messages=len(messages)):
                with self.assertRaises(ValidationError):
                    TextGenerationRequest(messages=messages)

    def test_invalid_options(self):
        for options in [
            {"max_output_tokens": 0},
            {"max_output_tokens": 1025},
            {"temperature": float("nan")},
            {"temperature": 1.1},
            {"output_format": "xml"},
            {"unknown": True},
        ]:
            with self.subTest(options=options):
                with self.assertRaises(ValidationError):
                    GenerationOptions(**options)

    def test_vision_prompt(self):
        with self.assertRaises(ValidationError):
            VisionGenerationRequest(prompt=" ")
        self.assertEqual(VisionGenerationRequest(prompt="Describe").prompt, "Describe")

    def test_image_metadata(self):
        image = ImageInput(image_bytes())
        self.assertEqual((image.width, image.height), (12, 8))
        self.assertEqual(image.media_type, "image/png")
        self.assertNotIn("data=", repr(image))

    def test_invalid_images(self):
        for data in [
            b"",
            b"not an image",
            "https://example.com/image.jpg",
            image_bytes("GIF"),
            image_bytes()[:20],
        ]:
            with self.subTest(data_type=type(data)):
                with self.assertRaises(InvalidImageInputError):
                    ImageInput(data)

    def test_image_limits(self):
        data = image_bytes()
        with patch(
            "visual_asset_intelligence.generation.image_input.MAX_IMAGE_BYTES", 10
        ):
            with self.assertRaises(InvalidImageInputError):
                ImageInput(data)
        with patch(
            "visual_asset_intelligence.generation.image_input.MAX_IMAGE_PIXELS", 10
        ):
            with self.assertRaises(InvalidImageInputError):
                ImageInput(data)
