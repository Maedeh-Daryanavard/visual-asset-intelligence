"""Resume local VLM extraction directly against the isolated evaluation catalog."""

import argparse
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

from visual_asset_intelligence.datasets.manifest import verify_manifest
from visual_asset_intelligence.generation.incremental_metadata import (
    build_plan,
    execute_plan,
    read_verified_image,
    select_scope,
)
from visual_asset_intelligence.generation.metadata_import import MetadataBatch
from visual_asset_intelligence.generation.smolvlm import (
    IMAGE_EDGE,
    MODEL_500_ID,
    MODEL_ID,
    PROVIDER_NAME,
    get_model_revision,
    resolve_snapshot,
)
from visual_asset_intelligence.generation.visual_metadata import (
    PROMPT_VERSION,
    PROMPTS,
    extract_metadata,
)

EVALUATION_DATABASE = "visual_asset_intelligence_evaluation"


def verify_database(session) -> None:
    from sqlalchemy import text

    database = session.execute(text("SELECT current_database()")).scalar_one()
    if database != EVALUATION_DATABASE:
        raise RuntimeError("Refusing access outside the isolated evaluation database.")


def write_report(path: Path, report: dict) -> None:
    """Atomically replace the report; the committed database is authoritative."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, delete=False
        ) as file:
            temporary = Path(file.name)
            json.dump(report, file, indent=2, allow_nan=False)
            file.write("\n")
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def run(args) -> None:
    from visual_asset_intelligence.database.repositories.visual_metadata_repository import (  # noqa: E501
        VisualMetadataRepository,
    )
    from visual_asset_intelligence.database.session import create_session

    root = Path.cwd()
    manifest = verify_manifest(args.manifest, root)
    if manifest["split"] != "test":
        raise ValueError("This pilot requires a verified test manifest.")
    samples = select_scope(
        manifest,
        limit=args.limit,
        per_scene=args.per_scene,
        all_assets=args.all_assets,
        seed=args.seed,
    )
    model_id = MODEL_500_ID if args.model == "500m" else MODEL_ID
    ids = {sample["asset_id"] for sample in samples}
    with create_session() as session:
        verify_database(session)
        repository = VisualMetadataRepository(session)
        plan = build_plan(
            samples,
            catalog_ids=repository.catalog_asset_ids(ids),
            covered_ids=repository.covered_asset_ids(ids, model_id),
            max_new=args.max_new,
        )
    print(f"Database: {EVALUATION_DATABASE}")
    print(f"Selected: {plan.selected_count}")
    print(f"Cached: {len(plan.cached)}")
    print(f"Scheduled: {len(plan.scheduled)}")
    print(f"Deferred: {len(plan.deferred)}", flush=True)
    outcomes = []
    report = {
        "status": "incomplete",
        "database": EVALUATION_DATABASE,
        "manifest_sha256": manifest["manifest_sha256"],
        "model": model_id,
        "model_revision": get_model_revision(model_id),
        "provider": PROVIDER_NAME,
        "prompt_version": PROMPT_VERSION,
        "schema_version": "1.1",
        "selected": plan.selected_count,
        "cached": len(plan.cached),
        "scheduled": len(plan.scheduled),
        "deferred": len(plan.deferred),
        "inference_attempted": False,
        "cached_ids": [sample["asset_id"] for sample in plan.cached],
        "scheduled_ids": [sample["asset_id"] for sample in plan.scheduled],
        "deferred_ids": [sample["asset_id"] for sample in plan.deferred],
        "outcomes": outcomes,
    }
    started = perf_counter()
    try:
        if args.plan_only:
            report["status"] = "planned"
        elif not plan.scheduled:
            print("All selected assets are cached; model not loaded.", flush=True)
            report["status"] = "passed"
        else:
            # Optional ML dependencies and model resolution are only reached
            # when at least one asset actually needs metadata.
            import psutil

            available = psutil.virtual_memory().available / 1024**3
            minimum = 4.5 if args.model == "500m" else 3.5
            print(f"Available RAM: {available:.2f} GiB", flush=True)
            if available < minimum:
                raise RuntimeError(f"Less than {minimum} GiB RAM available.")
            import torch
            import transformers

            from visual_asset_intelligence.generation.config import (
                GenerationSettings,
                ModelConfig,
            )
            from visual_asset_intelligence.generation.service import GenerationService

            resolve_snapshot(model_id=model_id)  # Local cache only.
            torch.set_num_threads(args.threads)
            context = {
                "manifest_sha256": manifest["manifest_sha256"],
                "split": manifest["split"],
                "selection_mode": "incremental",
                "seed": args.seed,
                "threads": args.threads,
                "device": "cpu",
                "dtype": "float32",
                "processor_longest_edge": IMAGE_EDGE,
                "torch_version": torch.__version__,
                "transformers_version": transformers.__version__,
                "prompts": PROMPTS,
            }
            service = GenerationService(
                GenerationSettings(
                    vision=ModelConfig(provider=PROVIDER_NAME, model=model_id)
                )
            )
            try:

                def process(sample):
                    image = read_verified_image(sample, root)
                    report["inference_attempted"] = True
                    metadata = extract_metadata(service, image)
                    if (
                        metadata.asset_id != sample["asset_id"]
                        or metadata.caption_response.provenance.model != model_id
                    ):
                        raise ValueError("Generated metadata identity mismatch.")
                    with create_session() as write_session, write_session.begin():
                        verify_database(write_session)
                        result = VisualMetadataRepository(write_session).save_batch(
                            MetadataBatch((metadata,), context)
                        )
                    print(
                        f"[{len(outcomes) + 1}/{len(plan.scheduled)}] "
                        f"{sample['filename']}: {metadata.caption[:100]}",
                        flush=True,
                    )
                    return result["inserted"] == 1

                execute_plan(plan, process, outcomes)
            finally:
                service.close()
            report["status"] = "passed"
    finally:
        inserted = sum(row["status"] == "inserted" for row in outcomes)
        unchanged = sum(row["status"] == "unchanged" for row in outcomes)
        failed = sum(row["status"] == "failed" for row in outcomes)
        report.update(
            inserted=inserted,
            unchanged_after_processing=unchanged,
            failed=failed,
            not_attempted=len(plan.scheduled) - len(outcomes),
            remaining_at_plan_scope=len(plan.deferred)
            + len(plan.scheduled)
            - inserted
            - unchanged,
            elapsed_seconds=perf_counter() - started,
        )
        write_report(args.output, report)
        print(
            json.dumps(
                {
                    key: report[key]
                    for key in (
                        "status",
                        "selected",
                        "cached",
                        "scheduled",
                        "deferred",
                        "inserted",
                        "unchanged_after_processing",
                        "failed",
                        "not_attempted",
                        "remaining_at_plan_scope",
                        "inference_attempted",
                        "elapsed_seconds",
                    )
                },
                indent=2,
            ),
            flush=True,
        )
        print(f"Report: {args.output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", choices=("500m", "256m"), default="500m")
    scope = parser.add_mutually_exclusive_group(required=True)
    scope.add_argument("--limit", type=int)
    scope.add_argument("--per-scene", type=int, choices=range(1, 6))
    scope.add_argument("--all", dest="all_assets", action="store_true")
    parser.add_argument("--max-new", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=4, choices=range(1, 9))
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()
    if args.max_new < 1:
        parser.error("--max-new must be positive.")
    if args.output.suffix.lower() != ".json":
        parser.error("Output must be a JSON file.")
    if args.output.resolve() == args.manifest.resolve():
        parser.error("Output must not overwrite the manifest.")
    run(args)


if __name__ == "__main__":
    main()
