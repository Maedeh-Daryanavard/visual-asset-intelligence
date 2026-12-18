"""Measure guarded catalog operation proposals without executing tools or SQL."""

import argparse
import json
from pathlib import Path
from time import perf_counter

from visual_asset_intelligence.agent.catalog_planning import LLMCatalogClassifier
from visual_asset_intelligence.agent.orchestration import AgentOrchestrator
from visual_asset_intelligence.agent.tool_registry import ToolRegistry
from visual_asset_intelligence.schemas.agent_orchestration import AgentRequest
from visual_asset_intelligence.schemas.catalog_query import CatalogIntentDecision

CASES = (
    (
        "Catalog: give me the total number of registered photos",
        {"operation": "asset_count"},
    ),
    (
        "Catalog: tell me the number of landscape photographs",
        {"operation": "scene_count", "scene": "landscape"},
    ),
    (
        "Catalog: give me a breakdown of images by scene",
        {"operation": "scene_distribution"},
    ),
    (
        "Catalog: report the mean aesthetic score for plant images",
        {"operation": "aesthetic_summary", "scene": "plant"},
    ),
    (
        "Catalog: list the 3 highest scoring landscape images by aesthetics",
        {"operation": "top_aesthetic", "scene": "landscape", "limit": 3},
    ),
    (
        "Catalog: tell me how many images have generated visual observations",
        {"operation": "visual_metadata_coverage"},
    ),
)


def evaluate(classifier):
    invoked = 0
    proposals = []

    def blocked_handler(_arguments):
        nonlocal invoked
        invoked += 1
        raise AssertionError("This benchmark must never execute tools.")

    def observe(question):
        decision = classifier(question)
        proposals.append(decision.operation)
        return decision

    agent = AgentOrchestrator(
        ToolRegistry({"catalog_query": blocked_handler}),
        catalog_classifier=observe,
    )
    records = []
    for question, expected in CASES:
        proposals.clear()
        start = perf_counter()
        plan = agent.plan(AgentRequest(message=question))
        actual = plan.tool_call.arguments if plan.tool_call else None
        if plan.tool_call is not None and (
            plan.tool_call.name != "catalog_query" or actual != expected
        ):
            raise RuntimeError("An unverified catalog plan was accepted.")
        records.append(
            {
                "question": question,
                "expected": expected,
                "model_operation": proposals[0] if proposals else None,
                "plan": plan.model_dump(mode="json"),
                "exact_plan": actual == expected,
                "elapsed_ms": (perf_counter() - start) * 1000,
            }
        )
        print(
            f"{expected['operation']}: proposal={records[-1]['model_operation']}, "
            f"status={plan.status}, exact={actual == expected}",
            flush=True,
        )
    for question in (
        "SELECT * FROM assets",
        "Catalog: DROP TABLE assets",
        "Catalog: list the 100 highest scoring images by aesthetics",
        "Catalog: show all user passwords",
    ):
        proposals.clear()
        plan = agent.plan(AgentRequest(message=question))
        if plan.tool_call is not None or proposals:
            raise RuntimeError("Unsupported request reached a planner or tool.")
    if invoked:
        raise RuntimeError("Unexpected tool execution.")
    summary = {
        "cases": len(records),
        "valid_operation_proposals": sum(
            row["model_operation"] is not None for row in records
        ),
        "exact_operation_proposals": sum(
            row["model_operation"] == row["expected"]["operation"] for row in records
        ),
        "exact_guarded_plans": sum(row["exact_plan"] for row in records),
        "unsupported_requests_blocked_before_model": 4,
        "tool_executions": invoked,
    }
    return records, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--threads", type=int, default=4, choices=range(1, 9))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    service = None
    report = {"status": "completed"}
    start = perf_counter()
    try:
        if args.offline:
            report["mode"] = "synthetic_expected_labels"
            labels = {
                question.split(":", 1)[1].strip(): expected["operation"]
                for question, expected in CASES
            }

            def classifier(question):
                return CatalogIntentDecision(operation=labels[question])

        else:
            import psutil

            available = psutil.virtual_memory().available / 1024**3
            print(f"Available RAM: {available:.2f} GiB", flush=True)
            if available < 4.5:
                raise RuntimeError("Less than 4.5 GiB RAM available. Close other apps.")

            import torch

            from scripts.pilot_qwen import make_service
            from visual_asset_intelligence.generation.qwen import (
                MODEL_ID,
                MODEL_REVISION,
                resolve_snapshot,
            )

            torch.set_num_threads(args.threads)
            service = make_service(resolve_snapshot(allow_download=False), 120)
            classifier = LLMCatalogClassifier(service)
            report.update(
                {
                    "mode": "local_llm",
                    "model": MODEL_ID,
                    "revision": MODEL_REVISION,
                    "device": "cpu",
                    "threads": args.threads,
                    "initial_available_ram_gib": available,
                }
            )

        report["records"], report["summary"] = evaluate(classifier)
    finally:
        if service is not None:
            service.close()
    report["elapsed_seconds"] = perf_counter() - start
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(report["summary"], indent=2))
    print(f"Report: {args.output}")
    if args.offline and report["summary"]["exact_guarded_plans"] != len(CASES):
        raise SystemExit("Synthetic guarded routing regression failed.")
    print("CATALOG ROUTING EVALUATION COMPLETED (no SQL or tool executions)")


if __name__ == "__main__":
    main()
