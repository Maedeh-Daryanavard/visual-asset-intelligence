"""Offline smoke checks for tool validation with strictly synthetic handlers."""

import argparse
import json

from visual_asset_intelligence.agent.errors import (
    ToolArgumentsError,
    ToolUnavailableError,
)
from visual_asset_intelligence.agent.tool_registry import TOOL_CATALOG, ToolRegistry


def synthetic_handler(args):
    """Echo validated arguments; this is not database or retrieval evidence."""
    return {"synthetic": True, "validated_arguments": args.model_dump(mode="json")}


def run():
    events = []

    def record(args):
        events.append(args)
        return synthetic_handler(args)

    registry = ToolRegistry({"image_search": record, "asset_details": record})
    result = registry.execute(
        {
            "name": "image_search",
            "arguments": {"query": "snowy mountains", "top_k": 3},
        }
    )
    assert result.name == "image_search" and result.data["synthetic"] is True
    print("PASS: Valid synthetic image search")

    result = registry.execute(
        {"name": "asset_details", "arguments": {"asset_id": "a" * 64}}
    )
    assert result.data["validated_arguments"]["asset_id"] == "a" * 64
    print("PASS: Valid synthetic asset details")

    for action in (
        {"name": "shell", "arguments": {"command": "list"}},
        {"name": "asset_details", "arguments": {}},
        {"name": "image_search", "arguments": {"query": "tree", "top_k": "3"}},
        {"name": "image_search", "arguments": {"query": "tree", "top_k": 100}},
        {"name": "asset_details", "arguments": {"asset_id": "C:/sample.jpg"}},
        {"name": "image_search", "arguments": {"query": "tree", "sql": "SELECT 1"}},
    ):
        try:
            registry.execute(action)
        except ToolArgumentsError:
            pass
        else:
            raise AssertionError("Invalid action was accepted.")
    print("PASS: Unknown tools and invalid arguments rejected")

    try:
        registry.execute(
            {"name": "aesthetic_results", "arguments": {"asset_id": "a" * 64}}
        )
    except ToolUnavailableError:
        pass
    else:
        raise AssertionError("Unbound tool was executed.")
    print("PASS: Unbound tools rejected")
    assert len(events) == 2
    print("PASS: Only two synthetic handlers invoked")
    print(f"Catalog definitions: {len(TOOL_CATALOG)}")
    print("TOOL REGISTRY SMOKE PASSED (NO REAL TOOL EXECUTION)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", action="store_true")
    args = parser.parse_args()
    if args.catalog:
        print(json.dumps(ToolRegistry().describe(available_only=False), indent=2))
    else:
        run()


if __name__ == "__main__":
    main()
