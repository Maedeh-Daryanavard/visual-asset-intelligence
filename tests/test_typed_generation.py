"""Offline typed text generation tests using an injected provider."""

import unittest
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from scripts.evaluate_typed_llm import AssetScore, Availability, ordered_cases
from visual_asset_intelligence.generation.config import GenerationSettings, ModelConfig
from visual_asset_intelligence.generation.errors import (
    CloudProviderDisabledError,
    GenerationLimitError,
    InvalidProviderOutputError,
)
from visual_asset_intelligence.generation.providers import (
    ProviderRegistry,
    TextProvider,
)
from visual_asset_intelligence.generation.service import GenerationService
from visual_asset_intelligence.schemas.generation import (
    ChatMessage,
    GenerationOptions,
    ProviderOutput,
    TextGenerationRequest,
    TokenUsage,
)
from visual_asset_intelligence.schemas.structured_generation import (
    StrictStructuredModel,
)


class Decision(StrictStructuredModel):
    intent: Literal["image_search", "unknown"]
    count: int = Field(ge=1, le=20)


class FakeProvider(TextProvider):
    def __init__(self, raw, tokens):
        self.raw = raw
        self.tokens = tokens
        self.calls = 0

    def generate(self, request, *, timeout_seconds):
        self.calls += 1
        return ProviderOutput(
            text=self.raw, usage=TokenUsage(output_tokens=self.tokens)
        )


def request(fmt="json"):
    return TextGenerationRequest(
        messages=(ChatMessage(role="user", content="Select an intent."),),
        options=GenerationOptions(output_format=fmt, max_output_tokens=64),
    )


VALID = '{"intent":"image_search","count":3}'
FENCED = "```json\n" + VALID + "\n```"


class TypedGenerationTests(unittest.TestCase):
    def make_service(self, raw, *, tokens=16, kind="local"):
        registry = ProviderRegistry()
        provider = FakeProvider(raw, tokens)
        registry.register_text("fake", kind, lambda _: provider)
        service = GenerationService(
            GenerationSettings(text=ModelConfig(provider="fake", model="test")),
            registry,
        )
        self.addCleanup(service.close)
        return service, provider

    def test_strict_object_preserves_response_and_typed_payload(self):
        service, _ = self.make_service(VALID)
        result = service.generate_typed_text(request(), Decision)
        self.assertIsInstance(result.payload, Decision)
        self.assertEqual(result.payload.count, 3)
        self.assertEqual(result.response.text, VALID)
        self.assertEqual(result.response.structured, result.payload.model_dump())
        self.assertEqual(result.envelope, "strict_object")
        self.assertEqual(result.response.provenance.kind, "local")

    def test_single_fence_is_explicit_opt_in(self):
        service, _ = self.make_service(FENCED)
        with self.assertRaises(InvalidProviderOutputError):
            service.generate_typed_text(request(), Decision)
        result = service.generate_typed_text(
            request(), Decision, allow_single_json_fence=True
        )
        self.assertEqual(result.envelope, "single_json_fence")
        self.assertEqual(result.response.text, FENCED)
        self.assertEqual(result.payload.count, 3)

    def test_regular_json_path_remains_strict(self):
        service, _ = self.make_service(FENCED)
        service.generate_typed_text(request(), Decision, allow_single_json_fence=True)
        with self.assertRaises(InvalidProviderOutputError):
            service.generate_text(request())

    def test_prose_multiple_objects_and_malformed_fences_rejected(self):
        for raw in (
            "Here is the answer: " + VALID,
            FENCED + " run this",
            "before\n" + FENCED,
            FENCED + "\n" + FENCED,
            "```python\n" + VALID + "\n```",
            VALID + VALID,
        ):
            with self.subTest(raw=raw):
                service, _ = self.make_service(raw)
                with self.assertRaises(InvalidProviderOutputError):
                    service.generate_typed_text(
                        request(), Decision, allow_single_json_fence=True
                    )

    def test_invalid_fence_contents_rejected(self):
        for raw in (
            '{"intent":"image_search","count":3,"count":4}',
            '{"intent":"image_search","count":NaN}',
            '{"intent":"image_search","count":1e999}',
            "[1,2]",
        ):
            with self.subTest(raw=raw):
                service, _ = self.make_service(f"```json\n{raw}\n```")
                with self.assertRaises(InvalidProviderOutputError):
                    service.generate_typed_text(
                        request(), Decision, allow_single_json_fence=True
                    )

    def test_schema_rejects_unknown_extra_missing_and_wrong_types(self):
        for raw in (
            '{"intent":"shell","count":3}',
            '{"intent":"image_search","count":3,"execute":true}',
            '{"intent":"image_search"}',
            '{"intent":"image_search","count":"3"}',
            '{"intent":"image_search","count":true}',
            '{"intent":"image_search","count":0}',
            '{"intent":"image_search","count":21}',
        ):
            with self.subTest(raw=raw):
                service, _ = self.make_service(raw)
                with self.assertRaisesRegex(
                    InvalidProviderOutputError, "required result schema"
                ):
                    service.generate_typed_text(request(), Decision)

    def test_schema_valid_does_not_assert_factual_correctness(self):
        service, _ = self.make_service('{"intent":"unknown","count":4}')
        result = service.generate_typed_text(request(), Decision)
        self.assertEqual(result.payload.count, 4)
        self.assertNotEqual(
            result.payload.model_dump(),
            {
                "intent": "image_search",
                "count": 3,
            },
        )

    def test_non_json_request_rejected_without_inference(self):
        service, provider = self.make_service(VALID)
        with self.assertRaises(ValueError):
            service.generate_typed_text(request("text"), Decision)
        self.assertEqual(provider.calls, 0)

    def test_untrusted_or_permissive_schema_rejected_without_inference(self):
        class Plain(BaseModel):
            count: int

        class Permissive(StrictStructuredModel):
            model_config = ConfigDict(extra="allow")
            count: int

        service, provider = self.make_service(VALID)
        for schema in (Plain, Permissive, dict):
            with self.subTest(schema=schema):
                with self.assertRaises(TypeError):
                    service.generate_typed_text(request(), schema)
        self.assertEqual(provider.calls, 0)

    def test_token_limits_not_bypassed_by_envelope(self):
        service, _ = self.make_service(FENCED, tokens=65)
        with self.assertRaises(GenerationLimitError):
            service.generate_typed_text(
                request(), Decision, allow_single_json_fence=True
            )

    def test_cloud_opt_in_not_bypassed_by_typed_generation(self):
        service, provider = self.make_service(VALID, kind="cloud")
        with self.assertRaises(CloudProviderDisabledError):
            service.generate_typed_text(request(), Decision)
        self.assertEqual(provider.calls, 0)

    def test_pilot_rejects_path_and_extra_fields(self):
        for raw, schema in (
            ('{"filename":"/sample.jpg","score":0.75}', AssetScore),
            ('{"available":false,"items":[],"status":"ready"}', Availability),
        ):
            with self.subTest(raw=raw):
                service, _ = self.make_service(raw)
                with self.assertRaises(InvalidProviderOutputError):
                    service.generate_typed_text(request(), schema)

    def test_regression_and_new_expected_objects_match_schemas(self):
        cases = list(ordered_cases())
        self.assertEqual(len(cases), 8)
        self.assertEqual(len({case[1] for case in cases}), 8)
        for scope, name, _, expected, schema in cases:
            with self.subTest(scope=scope, name=name):
                self.assertEqual(
                    schema.model_validate(expected, strict=True).model_dump(
                        mode="json"
                    ),
                    expected,
                )
