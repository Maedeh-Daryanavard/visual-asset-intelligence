"""Run image ingestion from the command line."""

import argparse
import json
import logging
from pathlib import Path

from visual_asset_intelligence.ingestion.pipeline import ingest_directory


def main() -> None:
    """Run the image ingestion command."""

    parser = argparse.ArgumentParser(description="Ingest images and extract metadata.")

    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path("data/raw/images"),
        help="Directory containing input images.",
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/image_metadata.json"),
        help="Output metadata JSON file.",
    )

    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s | %(message)s",
    )

    assets = ingest_directory(args.input_dir)

    args.output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    records = [asset.model_dump(mode="json") for asset in assets]

    with args.output.open("w", encoding="utf-8") as file:
        json.dump(records, file, indent=2, ensure_ascii=False)

    print(f"\nUnique images ingested: {len(assets)}")
    print(f"Metadata saved to: {args.output}")


if __name__ == "__main__":
    main()
