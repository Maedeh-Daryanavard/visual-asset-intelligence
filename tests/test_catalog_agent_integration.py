"""Model-free end-to-end catalog intent, evidence and confirmation tests."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import ValidationError

from visual_asset_intelligence.agent.assistant_runtime import (
    EphemeralQwenCatalogClassifier,
)
from visual_asset_intelligence.agent.assistant_service import AssistantService
from visual_asset_intelligence.agent.catalog_planning import LLMCatalogClassifier
from visual_asset_intelligence.agent.errors import (
    ToolArgumentsError,
    ToolExecutionError,
)
from visual_asset_intelligence.agent.live_tools import build_tool_registry
from visual_asset_intelligence.agent.orchestration import AgentOrchestrator
from visual_asset_intelligence.agent.tool_registry import ToolRegistry
from visual_asset_intelligence.api.assistant import router
from visual_asset_intelligence.generation.config import GenerationSettings, ModelConfig
from visual_asset_intelligence.generation.errors import ProviderUnavailableError
from visual_asset_intelligence.schemas.agent_orchestration import (
    AgentRequest,
    IntentDecision,
)
from visual_asset_intelligence.schemas.catalog_query import (
    CatalogIntentDecision,
    CatalogQuery,
    CatalogQueryResult,
)

VERSION = "sha256-example"
ASSET = "a" * 64
READY = "ready_for_confirmation"
PARAPHRASE = "Catalog: list the 3 highest scoring landscape images by aesthetics"


class CatalogAgentTests(unittest.TestCase):
    def setUp(self):
        self.catalog = Mock(return_value={"status": "ok"})
        self.image = Mock(return_value={"status": "ok"})
        self.image_classifier = Mock(return_value=IntentDecision(intent="image_search"))
        self.catalog_classifier = Mock(
            return_value=CatalogIntentDecision(operation="top_aesthetic")
        )
        self.registry = ToolRegistry(
            {"catalog_query": self.catalog, "image_search": self.image}
        )
        self.agent = AgentOrchestrator(
            self.registry,
            self.image_classifier,
            catalog_classifier=self.catalog_classifier,
        )

    def test_exact_questions_preempt_existing_image_intents(self):
        cases = (
            ("How many images are in the catalog?", {"operation": "asset_count"}),
            (
                "How many landscape images?",
                {"operation": "scene_count", "scene": "landscape"},
            ),
            ("Count images by scene", {"operation": "scene_distribution"}),
            (
                "What is the average aesthetic score?",
                {"operation": "aesthetic_summary"},
            ),
            (
                "Show the top 3 landscape images by aesthetic score",
                {"operation": "top_aesthetic", "scene": "landscape", "limit": 3},
            ),
            (
                "How many images have visual metadata?",
                {"operation": "visual_metadata_coverage"},
            ),
        )
        for question, arguments in cases:
            with self.subTest(question=question):
                plan = self.agent.plan(AgentRequest(message=question))
                self.assertEqual(plan.status, READY)
                self.assertEqual(plan.source, "explicit_rule")
                self.assertEqual(plan.tool_call.name, "catalog_query")
                self.assertEqual(plan.tool_call.arguments, arguments)
        self.catalog.assert_not_called()
        self.image.assert_not_called()
        self.image_classifier.assert_not_called()
        self.catalog_classifier.assert_not_called()

    def test_catalog_scope_cannot_fall_back_to_image_tool(self):
        for question in (
            "SELECT * FROM assets",
            "Count images; DROP TABLE assets",
            "Count images and delete them",
            "Top 100 images by aesthetic score",
            "How many unknown images?",
            "What is the average aesthetic score for two scenes?",
            "Catalog: give me raw SQL",
            "Catalog: show arbitrary salaries",
            "Catalog: list the 99 highest scoring images by aesthetics",
        ):
            with self.subTest(question=question):
                plan = self.agent.plan(AgentRequest(message=question))
                self.assertIsNone(plan.tool_call)
                self.assertIn(plan.status, ("clarify", "unsupported"))
        self.image_classifier.assert_not_called()
        self.catalog_classifier.assert_not_called()
        self.catalog.assert_not_called()
        self.image.assert_not_called()

    def test_image_search_with_count_words_remains_image_search(self):
        plan = self.agent.plan(
            AgentRequest(message="Find photos with a large number of people")
        )
        self.assertEqual(plan.status, READY)
        self.assertEqual(plan.tool_call.name, "image_search")
        self.catalog_classifier.assert_not_called()
        self.catalog.assert_not_called()

    def test_generic_model_cannot_authorize_catalog(self):
        self.image_classifier.return_value = IntentDecision(intent="catalog_query")
        plan = self.agent.plan(AgentRequest(message="Tell me something"))
        self.assertEqual(plan.status, "clarify")
        self.assertIsNone(plan.tool_call)

    def test_explicit_catalog_model_proposal_has_verified_arguments(self):
        plan = self.agent.plan(AgentRequest(message=PARAPHRASE))
        self.assertEqual(plan.status, READY)
        self.assertEqual(plan.source, "llm_proposal")
        self.assertEqual(
            plan.tool_call.arguments,
            {"operation": "top_aesthetic", "scene": "landscape", "limit": 3},
        )
        self.catalog_classifier.assert_called_once()
        self.image_classifier.assert_not_called()
        self.catalog.assert_not_called()

    def test_wrong_invalid_or_unavailable_model_never_executes(self):
        for proposal in (
            CatalogIntentDecision(operation="asset_count"),
            CatalogIntentDecision(operation="clarify"),
            {"operation": "top_aesthetic", "limit": 100},
            CatalogIntentDecision.model_construct(operation="delete"),
        ):
            self.catalog_classifier.return_value = proposal
            plan = self.agent.plan(AgentRequest(message=PARAPHRASE))
            self.assertEqual(plan.status, "clarify")
            self.assertIsNone(plan.tool_call)
        self.catalog_classifier.side_effect = ProviderUnavailableError("low RAM")
        plan = self.agent.plan(AgentRequest(message=PARAPHRASE))
        self.assertTrue(plan.model_failed)
        self.assertIsNone(plan.tool_call)
        self.catalog.assert_not_called()

    def test_conflicting_context_and_unavailable_tool(self):
        for context in (
            {"asset_id": ASSET},
            {"target_scene": "plant"},
            {"top_k": 10},
        ):
            plan = self.agent.plan(
                AgentRequest(
                    message="Show the top 3 landscape images by aesthetic score",
                    **context,
                )
            )
            self.assertEqual(plan.status, "clarify")
            self.assertIsNone(plan.tool_call)
        plan = AgentOrchestrator(ToolRegistry()).plan(
            AgentRequest(message="Count images")
        )
        self.assertEqual(plan.status, "unavailable")

    def test_invalid_tool_payloads_rejected(self):
        for args in (
            {"operation": "asset_count", "sql": "SELECT * FROM assets"},
            {"operation": "asset_count", "model_version": VERSION},
            {"operation": "scene_count", "scene": "unknown"},
            {"operation": "top_aesthetic", "limit": 100},
            {"operation": "delete"},
        ):
            with self.assertRaises(ToolArgumentsError):
                self.registry.execute({"name": "catalog_query", "arguments": args})
        self.catalog.assert_not_called()

    def test_api_preview_confirmation_replay_and_paraphrase(self):
        app = FastAPI()
        app.include_router(router)
        app.state.assistant_service = AssistantService(
            self.registry,
            aesthetic_model_version=VERSION,
            routing_mode="qwen_fallback",
            classifier=self.image_classifier,
            catalog_classifier=self.catalog_classifier,
        )
        with TestClient(app) as client:
            response = client.post("/assistant/plan", json={"message": PARAPHRASE})
            self.assertEqual(response.status_code, 200)
            preview = response.json()
            self.assertEqual(preview["plan"]["source"], "llm_proposal")
            token = preview["confirmation_token"]
            self.assertIsNotNone(token)
            self.catalog.assert_not_called()
            self.assertEqual(
                client.post(
                    "/assistant/execute",
                    json={"confirmation_token": token, "confirm": True, "sql": ""},
                ).status_code,
                422,
            )
            payload = {"confirmation_token": token, "confirm": True}
            confirmed = client.post("/assistant/execute", json=payload)
            self.assertEqual(confirmed.status_code, 200, confirmed.text)
            self.assertEqual(confirmed.json()["plan"], preview["plan"])
            self.catalog.assert_called_once_with(
                CatalogQuery(operation="top_aesthetic", scene="landscape", limit=3)
            )
            self.assertEqual(
                client.post("/assistant/execute", json=payload).status_code, 409
            )
            self.catalog.assert_called_once()

    def test_api_exact_question_does_not_load_model_and_cancel_is_final(self):
        service = AssistantService(
            self.registry,
            aesthetic_model_version=VERSION,
            routing_mode="qwen_fallback",
            classifier=self.image_classifier,
            catalog_classifier=self.catalog_classifier,
        )
        app = FastAPI()
        app.include_router(router)
        app.state.assistant_service = service
        with TestClient(app) as client:
            preview = client.post(
                "/assistant/plan", json={"message": "Count images"}
            ).json()
            self.assertEqual(preview["plan"]["source"], "explicit_rule")
            token = preview["confirmation_token"]
            self.assertEqual(
                client.post(
                    "/assistant/cancel", json={"confirmation_token": token}
                ).status_code,
                200,
            )
            self.assertEqual(
                client.post(
                    "/assistant/execute",
                    json={"confirmation_token": token, "confirm": True},
                ).status_code,
                409,
            )
        self.catalog.assert_not_called()
        self.catalog_classifier.assert_not_called()
        self.image_classifier.assert_not_called()


class CatalogBindingTests(unittest.TestCase):
    def setUp(self):
        self.query = Mock(
            return_value=CatalogQueryResult(
                query=CatalogQuery(operation="asset_count"),
                rows=[{"asset_count": 872}],
            )
        )
        self.registry = build_tool_registry(
            catalog=Mock(),
            semantic_search=Mock(),
            visual_search=Mock(),
            recommend=Mock(),
            aesthetic_model_version=VERSION,
            query_catalog=self.query,
        )
        self.call = {"name": "catalog_query", "arguments": {"operation": "asset_count"}}

    def test_binding_does_not_query_before_dispatch(self):
        self.assertIn("catalog_query", self.registry.available_names)
        self.registry.validate(self.call)
        self.query.assert_not_called()
        result = self.registry.execute(self.call)
        self.assertEqual(result.data["source"], "postgresql")
        self.assertEqual(result.data["rows"], [{"asset_count": 872}])

    def test_rejects_mismatched_results_and_private_evidence(self):
        self.query.return_value = CatalogQueryResult(
            query=CatalogQuery(operation="scene_count", scene="plant"),
            model_name="scene-aware-vit",
            model_version=VERSION,
            rows=[{"scene": "plant", "asset_count": 10}],
        )
        with self.assertRaises(ToolExecutionError):
            self.registry.execute(self.call)
        self.query.return_value = CatalogQueryResult.model_construct(
            query=CatalogQuery(operation="asset_count"),
            rows=[{"asset_count": 872, "file_path": "private/file.jpg"}],
        )
        with self.assertRaises(ToolExecutionError):
            self.registry.execute(self.call)

    def test_rank_rows_reject_paths(self):
        with self.assertRaises(ValidationError):
            CatalogQueryResult(
                query=CatalogQuery(operation="top_aesthetic", limit=1),
                rows=[
                    {
                        "asset_id": ASSET,
                        "filename": "private/file.jpg",
                        "scene": "plant",
                        "aesthetic_score": 0.9,
                    }
                ],
            )


class CatalogClassifierTests(unittest.TestCase):
    def test_typed_generation_asks_for_only_operation(self):
        generation = Mock()
        generation.generate_typed_text.return_value.payload = CatalogIntentDecision(
            operation="scene_count"
        )
        classifier = LLMCatalogClassifier(generation)
        self.assertEqual(classifier("Count plant images").operation, "scene_count")
        args, kwargs = generation.generate_typed_text.call_args
        self.assertIs(args[1], CatalogIntentDecision)
        self.assertTrue(kwargs["allow_single_json_fence"])

    def test_ephemeral_catalog_model_closes(self):
        settings = GenerationSettings(
            text=ModelConfig(provider="qwen", model="Qwen/Qwen2.5-0.5B-Instruct")
        )
        service = Mock()
        service.generate_typed_text.return_value.payload = CatalogIntentDecision(
            operation="asset_count"
        )
        psutil = SimpleNamespace(virtual_memory=lambda: Mock(available=6 * 1024**3))
        with patch.dict("sys.modules", {"psutil": psutil}):
            with patch(
                "visual_asset_intelligence.agent.assistant_runtime.GenerationService",
                return_value=service,
            ):
                decision = EphemeralQwenCatalogClassifier(settings)("Count images")
        self.assertEqual(decision.operation, "asset_count")
        service.close.assert_called_once()
