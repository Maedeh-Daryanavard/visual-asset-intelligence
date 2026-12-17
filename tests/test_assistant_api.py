"""Offline assistant preview/confirmation API regression tests."""

import unittest
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import Mock, patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from visual_asset_intelligence.agent.assistant_runtime import (
    EphemeralQwenClassifier,
    create_assistant_service,
)
from visual_asset_intelligence.agent.assistant_service import (
    AssistantService,
    InvalidConfirmationError,
    PendingPlanStore,
)
from visual_asset_intelligence.agent.tool_registry import ToolRegistry
from visual_asset_intelligence.api.assistant import router
from visual_asset_intelligence.generation.config import GenerationSettings, ModelConfig
from visual_asset_intelligence.generation.errors import (
    GenerationConfigError,
    ProviderUnavailableError,
)
from visual_asset_intelligence.schemas.agent_orchestration import IntentDecision

VERSION = "sha256-example"
ASSET = "a" * 64


class AssistantAPITests(unittest.TestCase):
    def setUp(self):
        self.handler = Mock(return_value={"status": "ok", "items": []})
        self.registry = ToolRegistry(
            {
                "image_search": self.handler,
                "asset_details": self.handler,
            }
        )
        self.now = 10.0
        self.pending = PendingPlanStore(
            ttl_seconds=3, max_pending=2, clock=lambda: self.now
        )
        self.service = AssistantService(
            self.registry, aesthetic_model_version=VERSION, pending=self.pending
        )
        self.app = FastAPI()
        self.app.include_router(router)
        self.app.state.assistant_service = self.service
        self.client = TestClient(self.app)
        self.addCleanup(self.client.close)

    def plan(self, message="Find 3 photos", **kwargs):
        payload = {"message": message, **kwargs}
        response = self.client.post("/assistant/plan", json=payload)
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.headers["Cache-Control"], "no-store")
        return response.json()

    def execute(self, token, **kwargs):
        return self.client.post(
            "/assistant/execute", json={"confirmation_token": token, **kwargs}
        )

    def test_disabled_config_and_routes(self):
        self.app.state.assistant_service = None
        self.assertFalse(self.client.get("/assistant/config").json()["enabled"])
        self.assertEqual(
            self.client.post(
                "/assistant/plan", json={"message": "Find images"}
            ).status_code,
            503,
        )
        self.handler.assert_not_called()

    def test_config_exposes_only_bound_tools(self):
        config = self.client.get("/assistant/config").json()
        self.assertTrue(config["enabled"])
        self.assertEqual(config["routing_mode"], "rules")
        tools = set(config["available_tools"])
        self.assertEqual(tools, {"image_search", "asset_details"})
        self.assertEqual(config["confirmation_ttl_seconds"], 3)

    def test_plan_is_preview_only(self):
        preview = self.plan()
        self.assertEqual(preview["plan"]["status"], "ready_for_confirmation")
        self.assertEqual(preview["expires_in_seconds"], 3)
        self.assertEqual(len(preview["confirmation_token"]), 64)
        self.handler.assert_not_called()

    def test_confirmed_plan_is_executed_exactly_once(self):
        preview = self.plan()
        token = preview["confirmation_token"]
        response = self.execute(token, confirm=True)
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["plan"], preview["plan"])
        self.assertEqual(body["result"]["name"], "image_search")
        self.assertEqual(self.handler.call_args.args[0].top_k, 3)
        self.assertEqual(self.execute(token, confirm=True).status_code, 409)
        self.handler.assert_called_once()

    def test_explicit_confirmation_is_strict(self):
        token = self.plan()["confirmation_token"]
        for value in (False, None, "true", 1):
            with self.subTest(value=value):
                self.assertEqual(self.execute(token, confirm=value).status_code, 422)
        self.assertEqual(self.execute(token).status_code, 422)
        self.handler.assert_not_called()
        self.assertEqual(self.execute(token, confirm=True).status_code, 200)

    def test_client_cannot_replace_tool_or_arguments(self):
        preview = self.plan()
        token = preview["confirmation_token"]
        preview["plan"]["tool_call"]["arguments"]["top_k"] = 10
        result = self.execute(token, confirm=True, plan=preview["plan"])
        self.assertEqual(result.status_code, 422)
        self.handler.assert_not_called()
        self.assertEqual(self.execute(token, confirm=True).status_code, 200)
        self.assertEqual(self.handler.call_args.args[0].top_k, 3)

    def test_expiration(self):
        token = self.plan()["confirmation_token"]
        self.now += 3
        self.assertEqual(self.execute(token, confirm=True).status_code, 409)
        self.handler.assert_not_called()

    def test_cancel_revokes_token(self):
        token = self.plan()["confirmation_token"]
        self.assertEqual(
            self.client.post(
                "/assistant/cancel", json={"confirmation_token": token}
            ).status_code,
            200,
        )
        self.assertEqual(self.execute(token, confirm=True).status_code, 409)
        self.handler.assert_not_called()

    def test_unknown_token(self):
        self.assertEqual(self.execute("f" * 64, confirm=True).status_code, 409)
        self.handler.assert_not_called()

    def test_clarify_and_unsupported_do_not_issue_tokens(self):
        for message, status in (
            ("Show details", "clarify"),
            ("Delete all assets", "unsupported"),
            ("Find 50 photos", "clarify"),
            ("Show caption and details", "clarify"),
        ):
            with self.subTest(message=message):
                preview = self.plan(message)
                self.assertEqual(preview["plan"]["status"], status)
                self.assertIsNone(preview["confirmation_token"])
        self.handler.assert_not_called()

    def test_unavailable_tool_does_not_issue_token(self):
        result = self.plan("Show the aesthetic score", asset_id=ASSET)
        self.assertEqual(result["plan"]["status"], "unavailable")
        self.assertIsNone(result["confirmation_token"])

    def test_payload_bounds(self):
        for payload in (
            {"message": "a" * 513},
            {"message": "Find photos", "top_k": 11},
            {"message": "Find photos", "tool_call": {"name": "unknown"}},
            {"message": "Find photos", "asset_id": "../path"},
        ):
            with self.subTest(payload=payload):
                self.assertEqual(
                    self.client.post("/assistant/plan", json=payload).status_code, 422
                )
        self.handler.assert_not_called()

    def test_capacity_limit_and_expired_cleanup(self):
        self.plan()
        self.plan()
        result = self.client.post("/assistant/plan", json={"message": "Find images"})
        self.assertEqual(result.status_code, 429)
        self.now += 4
        self.plan()
        self.handler.assert_not_called()

    def test_execution_failure_is_sanitized_and_consumes_token(self):
        self.handler.side_effect = RuntimeError("secret DB credentials")
        token = self.plan()["confirmation_token"]
        response = self.execute(token, confirm=True)
        self.assertEqual(response.status_code, 503)
        self.assertNotIn("secret", response.text)
        self.assertEqual(self.execute(token, confirm=True).status_code, 409)
        self.handler.assert_called_once()

    def test_rules_mode_does_not_infer_implicit_request(self):
        result = self.plan("I need snowy mountains")
        self.assertEqual(result["plan"]["status"], "clarify")
        self.assertIsNone(result["confirmation_token"])

    def test_fallback_only_for_implicit_requests(self):
        classifier = Mock(return_value=IntentDecision(intent="image_search"))
        self.app.state.assistant_service = AssistantService(
            self.registry,
            aesthetic_model_version=VERSION,
            routing_mode="qwen_fallback",
            classifier=classifier,
        )
        plan = self.plan()
        self.assertIsNone(plan["plan"]["model_intent"])
        classifier.assert_not_called()
        result = self.plan("I need snowy mountains")
        self.assertEqual(result["plan"]["model_intent"], "image_search")
        classifier.assert_called_once()
        self.handler.assert_not_called()

    def test_fallback_failure_clarifies(self):
        classifier = Mock(side_effect=ProviderUnavailableError("low RAM"))
        self.app.state.assistant_service = AssistantService(
            self.registry,
            aesthetic_model_version=VERSION,
            routing_mode="qwen_fallback",
            classifier=classifier,
        )
        result = self.plan("I need snowy mountains")
        self.assertTrue(result["plan"]["model_failed"])
        self.assertEqual(result["plan"]["status"], "clarify")
        self.assertIsNone(result["confirmation_token"])
        self.handler.assert_not_called()

    def test_concurrent_token_consumption_has_only_one_winner(self):
        token = self.plan()["confirmation_token"]

        def take():
            try:
                self.pending.take(token)
            except InvalidConfirmationError:
                return False
            return True

        with ThreadPoolExecutor(max_workers=2) as pool:
            outcomes = list(pool.map(lambda _: take(), range(2)))
        self.assertEqual(sum(outcomes), 1)
        self.handler.assert_not_called()

    def test_close_clears_pending_approvals(self):
        token = self.plan()["confirmation_token"]
        self.service.close()
        self.assertEqual(self.execute(token, confirm=True).status_code, 409)

    def test_busy_request_does_not_consume_token(self):
        token = self.plan()["confirmation_token"]
        self.service._operation.acquire()
        try:
            self.assertEqual(self.execute(token, confirm=True).status_code, 429)
        finally:
            self.service._operation.release()
        self.assertEqual(self.execute(token, confirm=True).status_code, 200)

    def test_runtime_disabled_and_configuration_guard(self):
        self.assertIsNone(create_assistant_service(None, environ={}))
        for env in (
            {"VAI_ASSISTANT_ENABLED": "yes"},
            {"VAI_ASSISTANT_ENABLED": "1"},
            {"VAI_ASSISTANT_ENABLED": "1", "HF_HUB_OFFLINE": "1"},
        ):
            with self.subTest(env=env):
                with self.assertRaises(GenerationConfigError):
                    create_assistant_service(None, environ=env)

    def test_runtime_uses_existing_manager(self):
        env = {
            "VAI_ASSISTANT_ENABLED": "1",
            "HF_HUB_OFFLINE": "1",
            "VAI_ASSISTANT_AESTHETIC_MODEL_VERSION": VERSION,
        }
        manager = object()
        with patch(
            "visual_asset_intelligence.agent.live_runtime.create_live_registry",
            return_value=self.registry,
        ) as bind:
            service = create_assistant_service(manager, environ=env)
        bind.assert_called_once_with(manager, aesthetic_model_version=VERSION)
        self.assertTrue(service.configuration().enabled)
        self.handler.assert_not_called()


class QwenFallbackTests(unittest.TestCase):
    def setUp(self):
        self.settings = GenerationSettings(
            text=ModelConfig(provider="qwen", model="Qwen/Qwen2.5-0.5B-Instruct")
        )
        self.classifier = EphemeralQwenClassifier(self.settings)

    def test_low_memory_skips_model(self):
        psutil = SimpleNamespace(virtual_memory=lambda: Mock(available=2 * 1024**3))
        with patch.dict("sys.modules", {"psutil": psutil}):
            with patch(
                "visual_asset_intelligence.agent.assistant_runtime.GenerationService"
            ) as factory:
                with self.assertRaises(ProviderUnavailableError):
                    self.classifier("I need mountains")
                factory.assert_not_called()

    def test_service_is_closed_after_typed_proposal(self):
        service = Mock()
        service.generate_typed_text.return_value.payload = IntentDecision(
            intent="image_search"
        )
        psutil = SimpleNamespace(virtual_memory=lambda: Mock(available=6 * 1024**3))
        with patch.dict("sys.modules", {"psutil": psutil}):
            with patch(
                "visual_asset_intelligence.agent.assistant_runtime.GenerationService",
                return_value=service,
            ):
                decision = self.classifier("I need mountains")
        self.assertEqual(decision.intent, "image_search")
        service.close.assert_called_once()

    def test_service_is_closed_even_when_generation_fails(self):
        service = Mock()
        service.generate_typed_text.side_effect = ProviderUnavailableError("failed")
        psutil = SimpleNamespace(virtual_memory=lambda: Mock(available=6 * 1024**3))
        with patch.dict("sys.modules", {"psutil": psutil}):
            with patch(
                "visual_asset_intelligence.agent.assistant_runtime.GenerationService",
                return_value=service,
            ):
                with self.assertRaises(ProviderUnavailableError):
                    self.classifier("I need mountains")
        service.close.assert_called_once()


if __name__ == "__main__":
    unittest.main()
