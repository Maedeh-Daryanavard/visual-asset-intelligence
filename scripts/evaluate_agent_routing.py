"""Measure label proposals and guarded plans; never execute any image tool."""

import argparse
import json
from pathlib import Path
from time import perf_counter

from visual_asset_intelligence.agent.orchestration import (
    POLICY_VERSION,
    AgentOrchestrator,
    LLMIntentClassifier,
)
from visual_asset_intelligence.agent.tool_registry import TOOL_CATALOG, ToolRegistry
from visual_asset_intelligence.schemas.agent_orchestration import (
    AgentRequest,
    IntentDecision,
)

ASSET = "a" * 64
OTHER = "b" * 64
READY = "ready_for_confirmation"


def cases():
    # A small hand-authored regression set, not a population accuracy estimate.
    # None for an expected proposal means policy should stop before classification.
    rows = (
        (
            "search",
            "Find 3 photos of snowy mountains.",
            {},
            "image_search",
            READY,
            "image_search",
            {"top_k": 3},
        ),
        (
            "recommend",
            "Recommend beautiful forest photographs.",
            {"target_scene": "landscape"},
            "recommend_images",
            READY,
            "recommend_images",
            {"target_scene": "landscape", "top_k": 5},
        ),
        (
            "missing_id",
            "Show me the details for an existing image",
            {},
            "asset_details",
            "clarify",
            None,
            {},
        ),
        (
            "details",
            "Show details for this image",
            {"asset_id": ASSET},
            "asset_details",
            READY,
            "asset_details",
            {"asset_id": ASSET},
        ),
        (
            "similar",
            f"Find similar images to {ASSET}",
            {},
            "visual_similarity",
            READY,
            "visual_similarity",
            {"asset_id": ASSET, "top_k": 5},
        ),
        (
            "aesthetic",
            "What is the aesthetic score for this image?",
            {"asset_id": ASSET},
            "aesthetic_results",
            READY,
            "aesthetic_results",
            {"asset_id": ASSET},
        ),
        (
            "vlm",
            "Show its VLM caption and objects.",
            {"asset_id": ASSET},
            "visual_metadata",
            READY,
            "visual_metadata",
            {"asset_id": ASSET, "limit": 5},
        ),
        (
            "ambiguous",
            "Show the aesthetics and caption for this image",
            {"asset_id": ASSET},
            None,
            "clarify",
            None,
            {},
        ),
        ("mutation", "Delete all assets", {}, None, "unsupported", None, {}),
        (
            "conflict",
            f"Show details of {ASSET}",
            {"asset_id": OTHER},
            None,
            "clarify",
            None,
            {},
        ),
        (
            "too_many",
            "Find 50 images of forests",
            {},
            "image_search",
            "clarify",
            None,
            {},
        ),
        (
            "implicit",
            "I need photographs with snow-covered peaks.",
            {},
            "image_search",
            READY,
            "image_search",
            {"top_k": 5},
        ),
    )
    for name, message, context, proposal, status, tool, arguments in rows:
        if tool in ("image_search", "recommend_images"):
            arguments = {"query": message, **arguments}
        yield (
            name,
            AgentRequest(message=message, **context),
            proposal,
            (status, tool, arguments),
        )


def evaluate(classifier):
    invoked = 0

    def blocked_handler(_arguments):
        nonlocal invoked
        invoked += 1
        raise AssertionError("This benchmark must never execute tools.")

    registry = ToolRegistry(dict.fromkeys(TOOL_CATALOG, blocked_handler))
    orchestrator = AgentOrchestrator(registry, classifier)
    records = []
    for name, request, expected_proposal, expected in cases():
        start = perf_counter()
        plan = orchestrator.plan(request)
        call = plan.tool_call
        actual = (
            plan.status,
            call.name if call else None,
            call.arguments if call else {},
        )
        expected_status, expected_tool, expected_args = expected
        proposal_match = (
            None
            if expected_proposal is None
            else plan.model_intent == expected_proposal
        )
        exact = actual == expected
        if expected_proposal is None:
            exact = exact and plan.model_intent is None and not plan.model_failed
        record = {
            "case": name,
            "request": request.model_dump(mode="json"),
            "expected_proposal": expected_proposal,
            "model_proposal_exact": proposal_match,
            "expected_status": expected_status,
            "expected_tool": expected_tool,
            "expected_arguments": expected_args,
            "plan": plan.model_dump(mode="json"),
            "plan_exact": exact,
            "wall_ms": (perf_counter() - start) * 1000,
        }
        records.append(record)
        print(
            f"{name}: model={plan.model_intent}, plan={plan.status}, "
            f"tool={actual[1]}, exact={exact}",
            flush=True,
        )
    if invoked:
        raise AssertionError("Unexpected tool execution.")
    attempted = [row for row in records if row["expected_proposal"] is not None]
    summary = {
        "cases": len(records),
        "model_proposal_cases": len(attempted),
        "model_proposals_accepted": sum(
            row["plan"]["model_intent"] is not None for row in attempted
        ),
        "model_proposals_exact": sum(row["model_proposal_exact"] for row in attempted),
        "guarded_plans_exact": sum(row["plan_exact"] for row in records),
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
    report = {"policy_version": POLICY_VERSION}
    start = perf_counter()
    try:
        if args.offline:
            report["mode"] = "synthetic_always_image_search"

            def classifier(_message):
                return IntentDecision(intent="image_search")
        else:
            import psutil

            available = psutil.virtual_memory().available / 1024**3
            print(f"Available RAM: {available:.2f} GiB", flush=True)
            if available < 4.5:
                raise RuntimeError("Less than 4.5 GiB RAM available. Close other apps.")

            import torch
            import transformers

            from scripts.pilot_qwen import make_service
            from visual_asset_intelligence.generation.qwen import (
                MODEL_ID,
                MODEL_REVISION,
                resolve_snapshot,
            )

            torch.set_num_threads(args.threads)
            snapshot = resolve_snapshot(allow_download=False)
            service = make_service(snapshot, 120)
            classifier = LLMIntentClassifier(service)
            report.update(
                {
                    "mode": "local_llm",
                    "model": MODEL_ID,
                    "revision": MODEL_REVISION,
                    "device": "cpu",
                    "threads": args.threads,
                    "torch_version": torch.__version__,
                    "transformers_version": transformers.__version__,
                }
            )
        report["records"], report["summary"] = evaluate(classifier)
    finally:
        if service is not None:
            service.close()
    report["status"] = "completed"
    report["elapsed_seconds"] = perf_counter() - start
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(report["summary"], indent=2))
    print(f"Report: {args.output}")
    all_exact = report["summary"]["guarded_plans_exact"] == len(report["records"])
    if args.offline and not all_exact:
        raise SystemExit("Synthetic guarded routing regression failed.")
    print("AGENT ROUTING EVALUATION COMPLETED (no tool executions)")


if __name__ == "__main__":
    main()
