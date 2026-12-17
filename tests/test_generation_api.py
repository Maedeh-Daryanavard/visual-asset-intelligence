"""The configuration endpoint is offline and exposes registration state only."""

import os
import unittest
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from visual_asset_intelligence.api.generation import router


class GenerationAPITests(unittest.TestCase):
    def setUp(self):
        app = FastAPI()
        app.include_router(router)
        self.client = TestClient(app)
        self.addCleanup(self.client.close)

    def get_config(self, environ):
        with patch.dict(os.environ, environ, clear=True):
            return self.client.get("/generation/config")

    def test_disabled_defaults(self):
        response = self.get_config({})
        self.assertEqual(response.status_code, 200)
        result = response.json()
        self.assertEqual(result["text"]["status"], "disabled")
        self.assertEqual(result["vision"]["status"], "disabled")
        self.assertFalse(result["cloud_allowed"])

    def test_mock_and_unknown_adapter(self):
        response = self.get_config(
            {
                "VAI_LLM_PROVIDER": "mock",
                "VAI_VLM_PROVIDER": "local",
                "VAI_VLM_MODEL": "future-model",
                "OPENAI_API_KEY": "private",
            }
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["text"]["kind"], "mock")
        self.assertEqual(response.json()["vision"]["status"], "adapter_unavailable")
        self.assertNotIn("private", response.text)

    def test_invalid_config(self):
        response = self.get_config({"VAI_LLM_PROVIDER": "local"})
        self.assertEqual(response.status_code, 503)
        self.assertEqual(
            response.json()["detail"], "Generation configuration is invalid."
        )
