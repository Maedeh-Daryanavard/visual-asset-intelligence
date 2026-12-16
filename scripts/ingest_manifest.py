"""Ingest a verified dataset manifest."""

import argparse
import json
from pathlib import Path
from time import perf_counter

from visual_asset_intelligence.ingestion.manifest import ingest_manifest


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Ingest images from a verified manifest."
    )

    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path("."),
    )

    args = parser.parse_args()

    started = perf_counter()

    assets = ingest_manifest(
        args.manifest,
        args.project_root,
    )

    records = [asset.model_dump(mode="json") for asset in assets]

    args.output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    args.output.write_text(
        json.dumps(records, indent=2, allow_nan=False),
        encoding="utf-8",
    )

    print("Manifest ingestion: PASSED")
    print("Assets:", len(assets))
    print("Output:", args.output)
    print(f"Elapsed: {perf_counter() - started:.2f} seconds")


if __name__ == "__main__":
    main()
