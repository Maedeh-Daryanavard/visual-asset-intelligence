"""Offline tests of dispatch, lifecycle, output boundaries and cloud opt-in."""

import unittest
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from threading import Event

from PIL import Image

from visual_asset_intelligence.generation.config import GenerationSettings, ModelConfig
from visual_asset_intelligence.generation.errors import (
    CloudProviderDisabledError,
    GenerationBusyError,
    GenerationDisabledError,
    GenerationLimitError,
    InvalidProviderOutputError,
    ProviderExecutionError,
    ProviderTimeoutError,
    ProviderUnavailableError,
)
from visual_asset_intelligence.generation.image_input import ImageInput
from visual_asset_intelligence.generation.providers import (
    ProviderRegistry,
    TextProvider,
    VisionProvider,
)
from visual_asset_intelligence.generation.service import GenerationService
from visual_asset_intelligence.schemas.generation import (
    GenerationOptions,
    ProviderOutput,
    TextGenerationRequest,
    TokenUsage,
    VisionGenerationRequest,
)


def text_request(**options):
    return TextGenerationRequest(
        messages=[{"role": "user", "content": "Describe the colors."}],
        options=GenerationOptions(**options),
    )


def image_input():
    buffer = BytesIO()
    Image.new("RGB", (32, 24)).save(buffer, format="PNG")
    return ImageInput(buffer.getvalue())


class FakeTextProvider(TextProvider):
    def __init__(self, events, output, failure=None):
        self.events = events
        self.output = output
        self.failure = failure

    def generate(self, request, *, timeout_seconds):
        self.events.append(("text", timeout_seconds))
        if self.failure:
            raise self.failure
        return self.output

    def close(self):
        self.events.append("close-text")


class FakeVisionProvider(VisionProvider):
    def __init__(self, events):
        self.events = events

    def generate(self, request, image, *, timeout_seconds):
        self.events.append(("vision", image.width, timeout_seconds))
        return ProviderOutput(text="Synthetic vision output")

    def close(self):
        self.events.append("close-vision")


class GenerationServiceTests(unittest.TestCase):
    def setUp(self):
        self.events = []
        self.registry = ProviderRegistry()
        self.settings = GenerationSettings(
            text=ModelConfig(provider="fake", model="text-v1", timeout_seconds=30),
            vision=ModelConfig(provider="fake", model="vision-v1"),
        )

    def register_text(self, output=None, failure=None, kind="local"):
        def factory(config):
            self.events.append(("load-text", config.model))
            return FakeTextProvider(
                self.events, output or ProviderOutput(text="Hello"), failure
            )

        self.registry.register_text("fake", kind, factory)

    def register_vision(self):
        def factory(config):
            self.events.append(("load-vision", config.model))
            return FakeVisionProvider(self.events)

        self.registry.register_vision("fake", "local", factory)

    def service(self, settings=None):
        service = GenerationService(settings or self.settings, self.registry)
        self.addCleanup(service.close)
        return service

    def test_disabled_and_unknown(self):
        with self.assertRaises(GenerationDisabledError):
            GenerationService(GenerationSettings()).generate_text(text_request())
        with self.assertRaises(ProviderUnavailableError):
            self.service().generate_text(text_request())

    def test_mock_both_modalities(self):
        service = GenerationService(
            GenerationSettings.from_env(
                {"VAI_LLM_PROVIDER": "mock", "VAI_VLM_PROVIDER": "mock"}
            )
        )
        self.addCleanup(service.close)
        result = service.generate_text(text_request(output_format="json"))
        self.assertTrue(result.provenance.is_mock)
        self.assertTrue(result.structured["mock"])
        self.assertIsNone(result.usage.output_tokens)
        result = service.generate_vision(
            VisionGenerationRequest(
                prompt="Describe",
                options=GenerationOptions(output_format="json"),
            ),
            image_input(),
        )
        self.assertEqual(result.structured["width"], 32)
        self.assertTrue(result.provenance.is_mock)

    def test_lazy_reuse_and_switch(self):
        self.register_text()
        self.register_vision()
        service = self.service()
        self.assertEqual(service.configuration().text.status, "registered")
        self.assertEqual(self.events, [])
        service.generate_text(text_request())
        service.generate_text(text_request())
        service.generate_vision(
            VisionGenerationRequest(prompt="Describe"), image_input()
        )
        service.close()
        service.close()
        self.assertEqual(
            self.events,
            [
                ("load-text", "text-v1"),
                ("text", 30.0),
                ("text", 30.0),
                "close-text",
                ("load-vision", "vision-v1"),
                ("vision", 32, 120.0),
                "close-vision",
            ],
        )

    def test_cloud_opt_in(self):
        self.register_text(kind="cloud")
        service = self.service()
        self.assertEqual(service.configuration().text.status, "cloud_blocked")
        with self.assertRaises(CloudProviderDisabledError):
            service.generate_text(text_request())
        self.assertEqual(self.events, [])
        allowed = self.service(self.settings.model_copy(update={"allow_cloud": True}))
        self.assertEqual(allowed.generate_text(text_request()).provenance.kind, "cloud")

    def test_preflight_token_limit(self):
        self.register_text()
        with self.assertRaises(GenerationLimitError):
            self.service().generate_text(text_request(max_output_tokens=257))
        self.assertEqual(self.events, [])

    def test_reported_token_limit(self):
        self.register_text(
            ProviderOutput(text="Hello", usage=TokenUsage(output_tokens=9))
        )
        with self.assertRaises(GenerationLimitError):
            self.service().generate_text(text_request(max_output_tokens=8))

    def test_json_validation(self):
        for output in [
            "[]",
            '{"a": NaN}',
            '{"a": 1e999}',
            '{"a":1,"a":2}',
            'answer {"a":1}',
            "   ",
        ]:
            with self.subTest(output=output):
                self.registry = ProviderRegistry()
                self.register_text(ProviderOutput(text=output))
                with self.assertRaises(InvalidProviderOutputError):
                    self.service().generate_text(text_request(output_format="json"))

    def test_valid_json(self):
        self.register_text(ProviderOutput(text='{"answer": "hello", "ok": true}'))
        result = self.service().generate_text(text_request(output_format="json"))
        self.assertEqual(result.structured, {"answer": "hello", "ok": True})

    def test_failure_messages(self):
        self.register_text(failure=RuntimeError("PRIVATE SECRET"))
        with self.assertRaisesRegex(ProviderExecutionError, "^Model inference failed."):
            self.service().generate_text(text_request())

    def test_timeout(self):
        self.register_text(failure=TimeoutError())
        with self.assertRaises(ProviderTimeoutError):
            self.service().generate_text(text_request())

    def test_registry_rejects_duplicate_and_reserved(self):
        self.register_text()
        with self.assertRaises(ValueError):
            self.register_text()
        with self.assertRaises(ValueError):
            self.registry.register_text("disabled", "mock", lambda _: None)

    def test_busy_request(self):
        entered = Event()
        release = Event()

        class BlockingProvider(TextProvider):
            def generate(self, request, *, timeout_seconds):
                entered.set()
                if not release.wait(5):
                    raise TimeoutError()
                return ProviderOutput(text="Done")

        self.registry.register_text("fake", "local", lambda _: BlockingProvider())
        service = self.service()
        with ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(service.generate_text, text_request())
            try:
                self.assertTrue(entered.wait(5))
                with self.assertRaises(GenerationBusyError):
                    service.generate_text(text_request())
            finally:
                release.set()
            self.assertEqual(future.result(timeout=5).text, "Done")
