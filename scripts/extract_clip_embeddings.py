"""Extract CLIP image embeddings for an image collection."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from visual_asset_intelligence.embeddings.clip import CLIPEmbedder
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
        default=Path("outputs/clip_embeddings"),
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=4,
    )

    parser.add_argument(
        "--threads",
        type=int,
        default=4,
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=None,
    )

    args = parser.parse_args()

    if args.batch_size < 1 or args.threads < 1:
        parser.error("Batch size and threads must be positive.")

    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive.")

    torch.set_num_threads(args.threads)

    assets = ingest_directory(args.input_dir)

    if args.limit is not None:
        assets = assets[: args.limit]

    if not assets:
        parser.error("No valid images found.")

    print(f"Valid unique images: {len(assets)}")

    embedder = CLIPEmbedder()

    vectors, metadata = extract_embeddings(
        assets=assets,
        embedder=embedder,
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

    metadata_json = [item.model_dump(mode="json") for item in metadata]

    (args.output_dir / "metadata.json").write_text(
        json.dumps(metadata_json, indent=2),
        encoding="utf-8",
    )

    print("\nCLIP extraction completed.")
    print(f"Model: {embedder.model_name}")
    print(f"Vector shape: {vectors.shape}")
    print(f"Output directory: {args.output_dir}")


if __name__ == "__main__":
    main()
