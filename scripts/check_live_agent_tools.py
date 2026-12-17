"""Execute six fixed, operator-approved tools against the isolated evaluation data."""

import argparse
import json
import os
from pathlib import Path
from time import perf_counter


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def database_snapshot():
    from sqlalchemy import func, select, text

    from visual_asset_intelligence.agent.live_runtime import read_only_session
    from visual_asset_intelligence.agent.live_tools import AESTHETIC_MODEL
    from visual_asset_intelligence.database.models import (
        AestheticPredictionRecord,
        Asset,
        AttributePredictionRecord,
        EmbeddingRecord,
        VisualMetadataRecord,
    )

    with read_only_session() as session:
        require(
            session.scalar(text("SELECT current_database()"))
            == "visual_asset_intelligence_evaluation",
            "Refusing to use a database other than the evaluation database.",
        )
        require(
            session.scalar(text("SHOW transaction_read_only")) == "on",
            "Database session is not read-only.",
        )
        counts = {
            model.__tablename__: session.scalar(select(func.count()).select_from(model))
            for model in (
                Asset,
                EmbeddingRecord,
                AestheticPredictionRecord,
                AttributePredictionRecord,
                VisualMetadataRecord,
            )
        }
        asset_ids = set(session.scalars(select(Asset.asset_id)))
        versions = list(
            session.scalars(
                select(AestheticPredictionRecord.model_version)
                .where(AestheticPredictionRecord.model_name == AESTHETIC_MODEL)
                .distinct()
                .order_by(AestheticPredictionRecord.model_version)
            )
        )
        eligible = set(
            session.scalars(
                select(VisualMetadataRecord.asset_id)
                .where(
                    VisualMetadataRecord.review_status.in_(("approved", "unreviewed"))
                )
                .distinct()
            )
        )
    return counts, asset_ids, versions, eligible


def inventory(client, collection):
    identifiers = []
    offset = None
    while True:
        points, offset = client.scroll(
            collection_name=collection,
            limit=100,
            offset=offset,
            with_payload=["asset_id"],
            with_vectors=False,
        )
        identifiers.extend(point.payload["asset_id"] for point in points)
        if offset is None:
            break
    require(len(identifiers) == len(set(identifiers)), "Duplicate vector asset IDs.")
    return set(identifiers)


def run(args):
    # Set before importing Transformers/Hugging Face. Reuse the cached CLIP only.
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    import psutil

    available = psutil.virtual_memory().available / 1024**3
    print(f"Available RAM: {available:.2f} GiB", flush=True)
    require(available >= 3.5, "Less than 3.5 GiB RAM available. Close other apps.")

    from visual_asset_intelligence.datasets.manifest import verify_manifest

    manifest = verify_manifest(args.manifest, Path(".").resolve())
    expected_ids = {row["asset_id"] for row in manifest["samples"]}
    require(len(expected_ids) == 872, "Expected the content-safe 872-image manifest.")
    before = database_snapshot()
    counts, ids, versions, metadata_ids = before
    require(ids == expected_ids, "Evaluation database and manifest differ.")
    require(len(versions) == 1, "Expected one stored specialist aesthetic version.")
    eligible = sorted(metadata_ids & expected_ids)
    require(bool(eligible), "No non-rejected VLM metadata available for the test.")
    asset_id = eligible[0]
    version = versions[0]
    require(args.storage.is_dir(), "Evaluation vector store directory is missing.")
    print("PASS: evaluation database, read-only transaction and manifest", flush=True)

    import torch
    from qdrant_client import QdrantClient

    from visual_asset_intelligence.agent.live_runtime import create_live_registry
    from visual_asset_intelligence.agent.orchestration import AgentOrchestrator
    from visual_asset_intelligence.agent.tool_registry import TOOL_CATALOG
    from visual_asset_intelligence.database.qdrant_store import (
        CLIP_COLLECTION,
        DEFAULT_COLLECTION,
    )
    from visual_asset_intelligence.database.vector_store_manager import (
        VectorStoreManager,
    )
    from visual_asset_intelligence.schemas.agent_orchestration import AgentRequest
    from visual_asset_intelligence.schemas.agent_tools import ToolCall

    torch.set_num_threads(args.threads)
    client = QdrantClient(path=str(args.storage), force_disable_check_same_thread=True)
    manager = None
    records = []
    start = perf_counter()
    collections = (DEFAULT_COLLECTION, CLIP_COLLECTION)

    try:
        # The existing manager can create absent collections; guard before constructing.
        for collection in collections:
            require(client.collection_exists(collection), "Vector collection missing.")
            require(
                inventory(client, collection) == expected_ids,
                "Vector collection and manifest differ.",
            )
        manager = VectorStoreManager(client=client)
        print("PASS: both existing vector collections match the manifest", flush=True)
        registry = create_live_registry(manager, aesthetic_model_version=version)
        require(set(registry.available_names) == set(TOOL_CATALOG), "Missing binding.")

        # A fixed operator-authored smoke suite. No LLM selects calls or arguments.
        requests = (
            ("asset_details", {"asset_id": asset_id}),
            ("aesthetic_results", {"asset_id": asset_id}),
            ("visual_metadata", {"asset_id": asset_id, "limit": 2}),
            ("visual_similarity", {"asset_id": asset_id, "top_k": 3}),
            ("image_search", {"query": "a photograph of mountains", "top_k": 3}),
            (
                "recommend_images",
                {
                    "query": "a photograph of mountains",
                    "top_k": 3,
                    "target_scene": "landscape",
                },
            ),
        )
        for name, arguments in requests:
            started = perf_counter()
            evidence = registry.execute(ToolCall(name=name, arguments=arguments)).data
            require(evidence["status"] == "ok", f"{name}: missing evidence.")
            if name == "asset_details":
                require(evidence["asset"]["asset_id"] == asset_id, "Wrong asset.")
            elif name == "aesthetic_results":
                prediction = evidence["prediction"]
                require(prediction["asset_id"] == asset_id, "Wrong prediction.")
                require(len(prediction["attributes"]) == 11, "Incomplete attributes.")
                require(prediction["model_version"] == version, "Version mismatch.")
            else:
                rows = evidence["results"]
                require(
                    0 < len(rows) <= (2 if name == "visual_metadata" else 3),
                    "Invalid result count.",
                )
                require(
                    all(row["asset_id"] in expected_ids for row in rows),
                    "Evidence outside manifest.",
                )
                if name == "visual_similarity":
                    require(
                        all(row["asset_id"] != asset_id for row in rows),
                        "Self match was returned.",
                    )
                if name == "visual_metadata":
                    require(
                        all(row["asset_id"] == asset_id for row in rows),
                        "Wrong VLM asset.",
                    )
                    require(
                        all(row["review_status"] != "rejected" for row in rows),
                        "Rejected VLM record returned.",
                    )
                if name == "recommend_images":
                    require(
                        evidence["candidates_with_predictions"] > 0,
                        "Specialist aesthetic evidence was not used.",
                    )
                    require(
                        evidence["personalization_active"] is False,
                        "Unexpected personalization.",
                    )
            records.append(
                {
                    "tool": name,
                    "arguments": arguments,
                    "evidence": evidence,
                    "elapsed_ms": (perf_counter() - started) * 1000,
                }
            )
            print(f"PASS: {name}", flush=True)

        missing = "0" * 64
        require(missing not in expected_ids, "Missing test identifier is present.")
        for name in (
            "asset_details",
            "aesthetic_results",
            "visual_metadata",
            "visual_similarity",
        ):
            result = registry.execute(
                ToolCall(name=name, arguments={"asset_id": missing})
            )
            require(result.data["status"] == "not_found", f"{name}: missing check.")
        print("PASS: missing asset handling", flush=True)

        # Exercise the actual orchestration boundary without loading Qwen.
        agent = AgentOrchestrator(registry)
        request = AgentRequest(message="Show details for this image", asset_id=asset_id)
        preview = agent.run(request)
        require(
            preview.plan.status == "ready_for_confirmation" and preview.result is None,
            "Preview incorrectly executed or could not plan.",
        )

        def approve(plan):
            return (
                plan.tool_call is not None
                and plan.tool_call.name == "asset_details"
                and plan.tool_call.arguments == {"asset_id": asset_id}
            )

        approved = agent.run(request, approve=approve)
        require(
            approved.result is not None
            and approved.result.data["status"] == "ok"
            and approved.result.data["asset"]["asset_id"] == asset_id,
            "Approved live orchestration did not return the requested asset.",
        )
        print("PASS: confirmation-gated live orchestration", flush=True)

        for collection in collections:
            require(
                inventory(client, collection) == expected_ids,
                "Vector inventory changed.",
            )
        require(database_snapshot() == before, "Evaluation database inventory changed.")
        print("PASS: database counts and vector inventories unchanged", flush=True)
    finally:
        if manager is not None:
            manager.close()
        client.close()

    report = {
        "status": "passed",
        "database": "visual_asset_intelligence_evaluation",
        "manifest_sha256": manifest["manifest_sha256"],
        "asset_count": len(expected_ids),
        "aesthetic_model_version": version,
        "database_counts": counts,
        "threads": args.threads,
        "llm_used": False,
        "tools_validated": len(records),
        "missing_asset_checks": 4,
        "confirmation_gated_live_orchestration": True,
        "elapsed_seconds": perf_counter() - start,
        "records": records,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(f"Report: {args.output}")
    print("REAL AGENT TOOLS SMOKE PASSED")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--storage", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4, choices=range(1, 9))
    run(parser.parse_args())


if __name__ == "__main__":
    main()
