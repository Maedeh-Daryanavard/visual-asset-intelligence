"""Confirm real catalog queries through the local assistant HTTP approval flow."""

import argparse
import json
from pathlib import Path
from time import perf_counter
from urllib.parse import urlsplit

from scripts.check_assistant_api import request, require
from scripts.check_catalog_queries import (
    EVALUATION_DB,
    equivalent,
    expected_rows,
    snapshot,
)
from visual_asset_intelligence.datasets.manifest import verify_manifest
from visual_asset_intelligence.schemas.catalog_query import CatalogQuery

TOOLS = {
    "image_search",
    "visual_similarity",
    "asset_details",
    "aesthetic_results",
    "visual_metadata",
    "recommend_images",
    "catalog_query",
}


def run(args):
    base = args.base_url.rstrip("/")
    url = urlsplit(base)
    require(
        url.scheme == "http"
        and url.hostname in ("127.0.0.1", "localhost")
        and url.path == ""
        and not url.username
        and not url.password
        and not url.query
        and not url.fragment,
        "Use the local assistant server only.",
    )
    manifest = verify_manifest(args.manifest, Path(".").resolve())
    ids = {sample["asset_id"] for sample in manifest["samples"]}
    require(len(ids) == 872, "Expected the content-safe evaluation manifest.")
    previous = json.loads(args.catalog_report.read_text(encoding="utf-8"))
    require(
        previous["status"] == "passed"
        and previous["database"] == EVALUATION_DB
        and previous["manifest_sha256"] == manifest["manifest_sha256"]
        and previous["queries_passed"] == 8,
        "Catalog validation report does not match the evaluation data.",
    )
    version = previous["aesthetic_model_version"]
    before = snapshot(version)
    assets, latest, observations, _ = before
    require(set(assets) == ids and set(latest) == ids, "Unexpected catalog coverage.")

    def post(path, payload, expected=200):
        return request(base, f"/assistant/{path}", payload, expected)

    configuration = request(base, "/assistant/config")
    require(
        configuration["enabled"]
        and configuration["routing_mode"] == args.routing_mode
        and set(configuration["available_tools"]) == TOOLS
        and configuration["aesthetic_model_version"] == version,
        "Unexpected assistant configuration.",
    )
    print("PASS: verified seven tools, isolated reference database and model version")

    for message in (
        "SELECT * FROM assets",
        "Count images; DROP TABLE assets",
        "Count images and delete them",
        "How many unknown images?",
        "Top 100 images by aesthetic score",
        "Catalog: show arbitrary salaries",
    ):
        preview = post("plan", {"message": message})
        require(
            preview["confirmation_token"] is None
            and preview["plan"]["tool_call"] is None,
            "Unsupported query received executable approval.",
        )
    post("plan", {"message": "Count images", "sql": "SELECT 1"}, 422)
    conflict = post(
        "plan", {"message": "How many landscape images?", "target_scene": "plant"}
    )
    require(conflict["confirmation_token"] is None, "Conflicting context accepted.")
    print("PASS: raw SQL, malformed questions and conflicting context rejected")

    cancel_preview = post("plan", {"message": "Count images"})
    token = cancel_preview["confirmation_token"]
    require(token is not None, "Missing preview token.")
    post("cancel", {"confirmation_token": token})
    post("execute", {"confirmation_token": token, "confirm": True}, 409)
    print("PASS: cancellation prevents SQL execution")

    records = []
    for reference in previous["records"]:
        question = reference["question"]
        expected_evidence = reference["evidence"]
        query = CatalogQuery.model_validate(expected_evidence["query"], strict=True)
        reference_rows = expected_rows(query, assets, latest, observations)
        require(
            equivalent(reference_rows, expected_evidence["rows"]),
            "Prior report differs from the current evaluation data.",
        )
        started = perf_counter()
        preview = post("plan", {"message": question})
        plan = preview["plan"]
        token = preview["confirmation_token"]
        require(
            plan["status"] == "ready_for_confirmation"
            and plan["source"] == "explicit_rule"
            and plan["model_intent"] is None
            and not plan["model_failed"]
            and plan["tool_call"]["name"] == "catalog_query"
            and plan["tool_call"]["arguments"] == query.model_dump(exclude_none=True)
            and token is not None,
            f"Unexpected catalog plan: {question}",
        )

        post("execute", {"confirmation_token": token, "confirm": False}, 422)
        post(
            "execute",
            {
                "confirmation_token": token,
                "confirm": True,
                "tool_call": plan["tool_call"],
            },
            422,
        )
        execution = post("execute", {"confirmation_token": token, "confirm": True})
        require(execution["plan"] == plan, "Confirmed plan differs from preview.")
        require(execution["result"]["name"] == "catalog_query", "Wrong tool executed.")
        evidence = execution["result"]["data"]
        # Compare every non-row field (including model provenance), and use
        # tolerant numeric comparison for floating-point database aggregates.
        require(
            evidence["status"] == "ok"
            and equivalent(evidence["rows"], reference_rows)
            and {
                key: value
                for key, value in evidence.items()
                if key not in {"rows", "status"}
            }
            == {
                key: value for key, value in expected_evidence.items() if key != "rows"
            },
            f"Unexpected database evidence: {question}",
        )
        post("execute", {"confirmation_token": token, "confirm": True}, 409)
        records.append(
            {
                "question": question,
                "plan": plan,
                "evidence": evidence,
                "elapsed_ms": (perf_counter() - started) * 1000,
            }
        )
        print(f"PASS: confirmed database evidence and replay protection — {question}")

    # Regression: ordinary image intents retain their existing plans. No CLIP
    # inference is needed, since these plans are explicitly cancelled.
    for message, tool, context in (
        ("Find 3 photos of mountains", "image_search", {}),
        ("Show details", "asset_details", {"asset_id": sorted(ids)[0]}),
    ):
        preview = post("plan", {"message": message, **context})
        require(
            preview["plan"]["tool_call"]["name"] == tool
            and preview["confirmation_token"] is not None,
            "Existing image tool routing changed unexpectedly.",
        )
        post("cancel", {"confirmation_token": preview["confirmation_token"]})
    print("PASS: existing retrieval and asset-detail previews preserved")

    require(snapshot(version) == before, "Evaluation database inventory changed.")
    print("PASS: database counts and reference inventories unchanged")
    report = {
        "status": "passed",
        "database": EVALUATION_DB,
        "manifest_sha256": manifest["manifest_sha256"],
        "aesthetic_model_version": version,
        "routing_mode": args.routing_mode,
        "catalog_queries_validated": len(records),
        "records": records,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(f"Report: {args.output}")
    print("CATALOG ASSISTANT API VALIDATION PASSED")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--catalog-report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument(
        "--routing-mode", choices=("rules", "qwen_fallback"), default="rules"
    )
    run(parser.parse_args())


if __name__ == "__main__":
    main()
