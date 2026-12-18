"""Offline agent tool registry tests; no database, models or network."""

import unittest
from unittest.mock import Mock

from visual_asset_intelligence.agent.errors import (
    ToolArgumentsError,
    ToolExecutionError,
    ToolResultError,
    ToolUnavailableError,
)
from visual_asset_intelligence.agent.tool_registry import (
    MAX_TOOL_RESULT_BYTES,
    TOOL_CATALOG,
    ToolRegistry,
    validate_tool_call,
)
from visual_asset_intelligence.schemas.agent_tools import ToolCall

ASSET = "a" * 64


def valid_call(name="image_search"):
    values = {
        "image_search": {"query": "snowy mountain", "top_k": 3},
        "visual_similarity": {"asset_id": ASSET, "top_k": 2},
        "asset_details": {"asset_id": ASSET},
        "aesthetic_results": {"asset_id": ASSET},
        "visual_metadata": {"asset_id": ASSET, "limit": 4},
        "recommend_images": {"query": "mountain", "target_scene": "landscape"},
        "catalog_query": {"operation": "asset_count"},
    }
    return {"name": name, "arguments": values[name]}


class AgentToolTests(unittest.TestCase):
    def setUp(self):
        self.handlers = {
            name: Mock(return_value={"synthetic": True}) for name in TOOL_CATALOG
        }
        self.registry = ToolRegistry(self.handlers)

    def test_all_seven_tool_calls_validated_and_dispatched(self):
        for name in TOOL_CATALOG:
            with self.subTest(name=name):
                result = self.registry.execute(valid_call(name))
                self.assertEqual(result.name, name)
                self.assertEqual(result.data, {"synthetic": True})
                self.handlers[name].assert_called_once()
                self.assertIsInstance(
                    self.handlers[name].call_args.args[0],
                    TOOL_CATALOG[name].arguments_model,
                )

    def test_default_top_k_is_bounded(self):
        _, args = validate_tool_call(
            {"name": "image_search", "arguments": {"query": "  tree  "}}
        )
        self.assertEqual(args.top_k, 5)
        self.assertEqual(args.query, "tree")

    def test_catalog_is_immutable(self):
        with self.assertRaises(TypeError):
            TOOL_CATALOG["shell"] = TOOL_CATALOG["image_search"]

    def test_registry_only_shows_bound_tools_by_default(self):
        registry = ToolRegistry({"image_search": self.handlers["image_search"]})
        self.assertEqual(registry.available_names, ("image_search",))
        self.assertEqual([x["name"] for x in registry.describe()], ["image_search"])
        descriptions = registry.describe(available_only=False)
        self.assertEqual(len(descriptions), 7)
        self.assertEqual(sum(row["available"] for row in descriptions), 1)
        self.assertNotIn("handler", descriptions[0])

    def test_no_default_handlers(self):
        registry = ToolRegistry()
        self.assertEqual(registry.describe(), [])
        with self.assertRaises(ToolUnavailableError):
            registry.execute(valid_call())

    def test_unavailable_known_tool_never_invoked(self):
        registry = ToolRegistry({"image_search": self.handlers["image_search"]})
        with self.assertRaises(ToolUnavailableError):
            registry.execute(valid_call("asset_details"))
        self.handlers["image_search"].assert_not_called()

    def test_registration_rejects_unknown_names_or_noncallables(self):
        for handlers in (
            {"shell": self.handlers["image_search"]},
            {"image_search": "some.path"},
        ):
            with self.subTest(handlers=handlers):
                with self.assertRaises(ValueError):
                    ToolRegistry(handlers)

    def test_registration_detaches_input_mapping(self):
        handlers = {"image_search": self.handlers["image_search"]}
        registry = ToolRegistry(handlers)
        handlers.clear()
        registry.execute(valid_call())
        self.handlers["image_search"].assert_called_once()

    def test_unknown_names_rejected(self):
        for name in ("shell", "execute_sql", "delete_asset", "upload_file"):
            with self.subTest(name=name):
                with self.assertRaises(ToolArgumentsError):
                    self.registry.execute({"name": name, "arguments": {}})
        for handler in self.handlers.values():
            handler.assert_not_called()

    def test_missing_asset_id_does_not_dispatch_other_tool(self):
        for name in (
            "asset_details",
            "aesthetic_results",
            "visual_similarity",
            "visual_metadata",
        ):
            with self.subTest(name=name):
                with self.assertRaises(ToolArgumentsError):
                    self.registry.execute({"name": name, "arguments": {}})
        for handler in self.handlers.values():
            handler.assert_not_called()

    def test_untrusted_ids_rejected(self):
        for value in ("/sample.jpg", "https://example.test/a.jpg", "A" * 64, "a" * 63):
            with self.subTest(value=value):
                with self.assertRaises(ToolArgumentsError):
                    self.registry.execute(
                        {"name": "asset_details", "arguments": {"asset_id": value}}
                    )
        self.handlers["asset_details"].assert_not_called()

    def test_bad_top_k_types_and_bounds_rejected(self):
        for value in (0, 11, -1, "3", True, 2.5):
            with self.subTest(value=value):
                with self.assertRaises(ToolArgumentsError):
                    self.registry.execute(
                        {
                            "name": "image_search",
                            "arguments": {"query": "tree", "top_k": value},
                        }
                    )
        self.handlers["image_search"].assert_not_called()

    def test_query_length_and_blank_rejected(self):
        for query in ("", "  ", "x" * 513, 15):
            with self.subTest(query=query):
                with self.assertRaises(ToolArgumentsError):
                    self.registry.execute(
                        {"name": "image_search", "arguments": {"query": query}}
                    )
        self.handlers["image_search"].assert_not_called()

    def test_unknown_scene_rejected(self):
        call = valid_call("recommend_images")
        call["arguments"]["target_scene"] = "unknown"
        with self.assertRaises(ToolArgumentsError):
            self.registry.execute(call)
        self.handlers["recommend_images"].assert_not_called()

    def test_extra_argument_and_model_override_rejected(self):
        for key in ("sql", "url", "command", "model_name", "profile_id"):
            with self.subTest(key=key):
                call = valid_call()
                call["arguments"][key] = "untrusted"
                with self.assertRaises(ToolArgumentsError):
                    self.registry.execute(call)
        self.handlers["image_search"].assert_not_called()

    def test_extra_proposal_field_rejected(self):
        call = valid_call()
        call["handler"] = "untrusted"
        with self.assertRaises(ToolArgumentsError):
            self.registry.execute(call)
        self.handlers["image_search"].assert_not_called()

    def test_revalidates_mutable_arguments_before_execution(self):
        call = ToolCall.model_validate(valid_call())
        call.arguments["top_k"] = 100
        with self.assertRaises(ToolArgumentsError):
            self.registry.execute(call)
        self.handlers["image_search"].assert_not_called()

    def test_validate_only_does_not_call_handler(self):
        spec, payload = self.registry.validate(valid_call())
        self.assertEqual(spec.name, "image_search")
        self.assertEqual(payload.top_k, 3)
        self.handlers["image_search"].assert_not_called()

    def test_handler_failure_is_safe_and_not_retried(self):
        self.handlers["image_search"].side_effect = RuntimeError("PRIVATE SECRET")
        with self.assertRaisesRegex(ToolExecutionError, "^Tool execution failed\\.$"):
            self.registry.execute(valid_call())
        self.handlers["image_search"].assert_called_once()
        self.handlers["asset_details"].assert_not_called()

    def test_invalid_handler_result_rejected(self):
        for value in (["list"], {"bad": object()}, {"bad": float("nan")}, {3: "bad"}):
            with self.subTest(value=value):
                self.handlers["image_search"].return_value = value
                with self.assertRaises(ToolResultError):
                    self.registry.execute(valid_call())

    def test_evidence_byte_limit_includes_utf8(self):
        self.handlers["image_search"].return_value = {
            "large": "é" * MAX_TOOL_RESULT_BYTES
        }
        with self.assertRaises(ToolResultError):
            self.registry.execute(valid_call())

    def test_result_detached_from_handler_owned_data(self):
        source = {"results": [{"name": "tree"}]}
        self.handlers["image_search"].return_value = source
        result = self.registry.execute(valid_call())
        source["results"][0]["name"] = "modified"
        self.assertEqual(result.data["results"][0]["name"], "tree")
