"""Extract and save DINOv2 visual embeddings."""

import argparse
import json
import logging
from pathlib import Path

import numpy as np

from visual_asset_intelligence.embeddings.dinov2 import DINOv2Embedder
from visual_asset_intelligence.embeddings.pipeline import extract_embeddings
from visual_asset_intelligence.ingestion.pipeline import ingest_directory


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path("data/raw/images"),
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/embeddings"),
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=4,
    )

    args = parser.parse_args()

    if args.batch_size <= 0:
        parser.error("Batch size must be positive.")

    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s | %(message)s",
    )

    assets = ingest_directory(args.input_dir)

    if not assets:
        raise RuntimeError("No valid images found.")

    embedder = DINOv2Embedder()

    vectors, metadata = extract_embeddings(
        assets,
        embedder,
        batch_size=args.batch_size,
    )

    args.output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    np.save(
        args.output_dir / "vectors.npy",
        vectors,
        allow_pickle=False,
    )

    records = [item.model_dump(mode="json") for item in metadata]

    metadata_path = args.output_dir / "metadata.json"

    metadata_path.write_text(
        json.dumps(records, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print(f"Images processed: {len(metadata)}")
    print(f"Embedding shape: {vectors.shape}")
    print(f"Results saved to: {args.output_dir}")


if __name__ == "__main__":
    main()
