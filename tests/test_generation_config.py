"""Configuration must remain independent of model and database dependencies."""

import unittest

from visual_asset_intelligence.generation.config import GenerationSettings
from visual_asset_intelligence.generation.errors import GenerationConfigError
from visual_asset_intelligence.generation.service import GenerationService


class GenerationConfigTests(unittest.TestCase):
    def test_defaults(self):
        settings = GenerationSettings.from_env({})
        self.assertEqual(settings.text.provider, "disabled")
        self.assertEqual(settings.vision.provider, "disabled")
        self.assertFalse(settings.allow_cloud)
        self.assertEqual(
            GenerationService(settings).configuration().text.status, "disabled"
        )

    def test_mock_defaults(self):
        settings = GenerationSettings.from_env(
            {"VAI_LLM_PROVIDER": "mock", "VAI_VLM_PROVIDER": "mock"}
        )
        self.assertEqual(settings.text.model, "mock-text-v1")
        self.assertEqual(settings.vision.model, "mock-vision-v1")

    def test_unregistered_provider(self):
        settings = GenerationSettings.from_env(
            {
                "VAI_LLM_PROVIDER": "local-text",
                "VAI_LLM_MODEL": "example",
                "VAI_LLM_MAX_OUTPUT_TOKENS": "64",
                "VAI_LLM_TIMEOUT_SECONDS": "30",
            }
        )
        result = GenerationService(settings).configuration()
        self.assertEqual(result.text.status, "adapter_unavailable")
        self.assertEqual(result.text.max_output_tokens, 64)
        self.assertEqual(result.text.timeout_seconds, 30)

    def test_cloud_opt_in(self):
        settings = GenerationSettings.from_env({"VAI_GENERATION_ALLOW_CLOUD": "true"})
        self.assertTrue(settings.allow_cloud)

    def test_invalid_configuration(self):
        for environment in [
            {"VAI_LLM_PROVIDER": "local"},
            {"VAI_LLM_MODEL": "unexpected"},
            {"VAI_LLM_PROVIDER": "not a slug"},
            {"VAI_VLM_MAX_OUTPUT_TOKENS": "0"},
            {"VAI_VLM_TIMEOUT_SECONDS": "nan"},
            {"VAI_GENERATION_ALLOW_CLOUD": "invalid"},
        ]:
            with self.subTest(environment=environment):
                with self.assertRaises(GenerationConfigError):
                    GenerationSettings.from_env(environment)

    def test_secrets_are_not_exposed(self):
        settings = GenerationSettings.from_env(
            {"OPENAI_API_KEY": "private-key", "VAI_DB_PASSWORD": "private-db"}
        )
        self.assertNotIn("private", settings.model_dump_json())
