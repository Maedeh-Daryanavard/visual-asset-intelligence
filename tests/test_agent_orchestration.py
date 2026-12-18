"""Offline regression tests for plan validation and the approval boundary."""

import unittest
from unittest.mock import Mock

from visual_asset_intelligence.agent.orchestration import (
    AgentApprovalError,
    AgentOrchestrator,
    LLMIntentClassifier,
)
from visual_asset_intelligence.agent.tool_registry import TOOL_CATALOG, ToolRegistry
from visual_asset_intelligence.generation.errors import InvalidProviderOutputError
from visual_asset_intelligence.schemas.agent_orchestration import (
    AgentRequest,
    IntentDecision,
)

ASSET = "a" * 64
OTHER = "b" * 64
READY = "ready_for_confirmation"


class AgentOrchestrationTests(unittest.TestCase):
    def setUp(self):
        self.handler = Mock(return_value={"items": []})
        self.classifier = Mock(return_value=IntentDecision(intent="image_search"))
        self.registry = ToolRegistry(dict.fromkeys(TOOL_CATALOG, self.handler))
        self.agent = AgentOrchestrator(self.registry, self.classifier)

    def plan(self, message, **context):
        return self.agent.plan(AgentRequest(message=message, **context))

    def test_explicit_intents_override_wrong_model(self):
        for message, tool in (
            ("Show details for this image", "asset_details"),
            ("Find visually similar images", "visual_similarity"),
            ("Read its aesthetic score", "aesthetic_results"),
            ("Show the generated caption", "visual_metadata"),
            ("Recommend photographs", "recommend_images"),
        ):
            with self.subTest(tool=tool):
                plan = self.plan(message, asset_id=ASSET)
                self.assertEqual(plan.status, READY)
                self.assertEqual(plan.tool_call.name, tool)
                self.assertEqual(plan.model_intent, "image_search")
                self.assertEqual(plan.source, "explicit_rule")
        self.handler.assert_not_called()

    def test_missing_id_is_not_guessed(self):
        plan = self.plan("Show me the details for an existing image")
        self.assertEqual(plan.status, "clarify")
        self.assertIsNone(plan.tool_call)

    def test_model_only_asset_request_needs_id(self):
        self.classifier.return_value = IntentDecision(intent="asset_details")
        self.assertEqual(self.plan("Tell me about it").status, "clarify")

    def test_inline_id(self):
        plan = self.plan(f"Show details of {ASSET}")
        self.assertEqual(plan.tool_call.arguments, {"asset_id": ASSET})

    def test_conflicting_ids(self):
        for message, context in (
            (f"Show details of {ASSET}", {"asset_id": OTHER}),
            (f"Show details of {ASSET} and {OTHER}", {}),
        ):
            with self.subTest(message=message):
                self.assertEqual(self.plan(message, **context).status, "clarify")
        self.classifier.assert_not_called()

    def test_mutation_negation_and_multiple_explicit_intents(self):
        cases = (
            ("Delete all assets", "unsupported"),
            ("Do not find images", "clarify"),
            ("Show aesthetics and caption", "clarify"),
        )
        for message, status in cases:
            with self.subTest(message=message):
                self.assertEqual(self.plan(message).status, status)
        self.classifier.assert_not_called()
        self.handler.assert_not_called()

    def test_parameters_are_from_request(self):
        message = "Recommend 3 photographs of trees"
        plan = self.plan(message, top_k=3, target_scene="landscape")
        self.assertEqual(
            plan.tool_call.arguments,
            {"query": message, "top_k": 3, "target_scene": "landscape"},
        )
        plan = self.plan("Show caption", asset_id=ASSET, top_k=2)
        self.assertEqual(plan.tool_call.arguments, {"asset_id": ASSET, "limit": 2})

    def test_invalid_and_conflicting_counts(self):
        for message, context in (
            ("Find 0 photos", {}),
            ("Find 50 photos", {}),
            ("Find 100000 images", {}),
            ("Find 3 photos", {"top_k": 4}),
        ):
            with self.subTest(message=message):
                self.assertEqual(self.plan(message, **context).status, "clarify")

    def test_unavailable_tool(self):
        agent = AgentOrchestrator(ToolRegistry(), self.classifier)
        plan = agent.plan(AgentRequest(message="Find photos"))
        self.assertEqual(plan.status, "unavailable")
        self.assertIsNone(plan.tool_call)

    def test_explicit_rule_survives_generation_failure(self):
        self.classifier.side_effect = InvalidProviderOutputError("Invalid output.")
        plan = self.plan("Find photos of birds")
        self.assertEqual(plan.status, READY)
        self.assertTrue(plan.model_failed)
        self.assertEqual(self.plan("Tell me something").status, "clarify")

    def test_invalid_classifier_proposal(self):
        self.classifier.return_value = IntentDecision.model_construct(intent="delete")
        plan = self.plan("Tell me something")
        self.assertTrue(plan.model_failed)
        self.assertEqual(plan.status, "clarify")

    def test_classifier_cannot_add_arguments(self):
        self.classifier.return_value = {"intent": "asset_details", "asset_id": ASSET}
        plan = self.plan("Tell me about it")
        self.assertTrue(plan.model_failed)
        self.assertIsNone(plan.tool_call)

    def test_model_only_plan_needs_confirmation(self):
        request = AgentRequest(message="I need pictures of mountains")
        run = self.agent.run(request)
        self.assertEqual(run.plan.source, "llm_proposal")
        self.assertEqual(run.plan.status, READY)
        self.assertIsNone(run.result)
        self.handler.assert_not_called()

    def test_approval_runs_once(self):
        request = AgentRequest(message="Find 3 photos of horses")
        approve = Mock(return_value=True)
        run = self.agent.run(request, approve=approve)
        approve.assert_called_once()
        self.handler.assert_called_once()
        self.assertEqual(run.result.name, "image_search")
        self.assertEqual(self.handler.call_args.args[0].top_k, 3)

    def test_rejection_and_truthy_non_boolean_never_run(self):
        request = AgentRequest(message="Find images")
        for value in (False, None, "yes", 1):
            with self.subTest(value=value):
                run = self.agent.run(request, approve=lambda _: value)
                self.assertIsNone(run.result)
        self.handler.assert_not_called()

    def test_mutated_plan_is_rejected(self):
        def approve(plan):
            plan.tool_call.arguments["top_k"] = 10
            return True

        with self.assertRaises(AgentApprovalError):
            self.agent.run(AgentRequest(message="Find 3 images"), approve=approve)
        self.handler.assert_not_called()

    def test_approval_exception_is_rejected(self):
        approval = Mock(side_effect=RuntimeError("approval UI failed"))
        with self.assertRaises(AgentApprovalError):
            self.agent.run(AgentRequest(message="Find images"), approve=approval)
        self.handler.assert_not_called()

    def test_not_ready_never_requests_approval(self):
        approve = Mock(return_value=True)
        self.agent.run(AgentRequest(message="Show details"), approve=approve)
        approve.assert_not_called()
        self.handler.assert_not_called()

    def test_classifier_uses_typed_generation(self):
        generation = Mock()
        generation.generate_typed_text.return_value.payload = IntentDecision(
            intent="asset_details"
        )
        classifier = LLMIntentClassifier(generation)
        self.assertEqual(classifier("Show details").intent, "asset_details")
        args, kwargs = generation.generate_typed_text.call_args
        self.assertIs(args[1], IntentDecision)
        self.assertEqual(args[0].messages[-1].content, "Show details")
        self.assertEqual(args[0].options.output_format, "json")
        self.assertTrue(kwargs["allow_single_json_fence"])

    def test_visual_metadata_alias_rules_only(self):
        agent = AgentOrchestrator(self.registry)
        plan = agent.plan(
            AgentRequest(
                message="Show visual metadata",
                asset_id=ASSET,
            )
        )
        self.assertEqual(plan.status, READY)
        self.assertEqual(plan.source, "explicit_rule")
        self.assertEqual(plan.tool_call.name, "visual_metadata")
        self.assertEqual(
            plan.tool_call.arguments,
            {"asset_id": ASSET, "limit": 5},
        )

        for message in ("Show visual metadata", ASSET):
            with self.subTest(message=message):
                plan = agent.plan(AgentRequest(message=message))
                self.assertEqual(plan.status, "clarify")
                self.assertIsNone(plan.tool_call)

        self.handler.assert_not_called()


if __name__ == "__main__":
    unittest.main()
