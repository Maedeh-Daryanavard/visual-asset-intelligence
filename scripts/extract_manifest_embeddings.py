"""Extract cached DINOv2 or CLIP embeddings from a manifest."""

import argparse
import hashlib
import inspect
import json
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch

from visual_asset_intelligence.embeddings.cache import EmbeddingCache
from visual_asset_intelligence.embeddings.incremental import (
    extract_incrementally,
)
from visual_asset_intelligence.ingestion.manifest import ingest_manifest
from visual_asset_intelligence.preprocessing.image import load_rgb_image


def fingerprint_model(embedder) -> str:
    """Fingerprint the actual loaded model parameters."""
    digest = hashlib.sha256()

    for name, tensor in sorted(embedder.model.state_dict().items()):
        digest.update(name.encode("utf-8"))

        value = tensor.detach().cpu().contiguous()

        digest.update(str(value.dtype).encode("utf-8"))
        digest.update(str(tuple(value.shape)).encode("utf-8"))

        digest.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())

    return digest.hexdigest()


def build_configuration(embedder) -> dict:
    """Capture model and preprocessing identity."""
    processor = getattr(embedder, "processor", None)

    if processor is None:
        processor = getattr(
            embedder,
            "image_processor",
            None,
        )

    if processor is None:
        raise RuntimeError("Image processor is unavailable.")

    image_processor = getattr(
        processor,
        "image_processor",
        processor,
    )

    return {
        "model_name": embedder.model_name,
        "model_weights_sha256": fingerprint_model(embedder),
        "model_config": embedder.model.config.to_dict(),
        "processor_config": image_processor.to_dict(),
        "embedder_source": inspect.getsource(type(embedder)),
        "preprocessing_source": inspect.getsource(load_rgb_image),
        "torch_version": version("torch"),
        "transformers_version": version("transformers"),
        "numpy_version": version("numpy"),
        "pillow_version": version("pillow"),
        "device": "cpu",
    }


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--manifest",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--model",
        choices=("dinov2", "clip"),
        required=True,
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--cache-dir",
        type=Path,
        required=True,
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
        "--project-root",
        type=Path,
        default=Path("."),
    )

    args = parser.parse_args()

    if args.batch_size <= 0 or args.threads <= 0:
        parser.error("Batch size and threads must be positive.")

    torch.set_num_threads(args.threads)

    assets = ingest_manifest(
        args.manifest,
        args.project_root,
    )

    if args.model == "dinov2":
        from visual_asset_intelligence.embeddings.dinov2 import (
            DINOv2Embedder,
        )

        embedder = DINOv2Embedder()

    else:
        from visual_asset_intelligence.embeddings.clip import (
            CLIPEmbedder,
        )

        embedder = CLIPEmbedder()

    configuration = build_configuration(embedder)

    cache = EmbeddingCache(
        root=args.cache_dir,
        configuration=configuration,
        dimension=embedder.embedding_dim,
    )

    vectors, metadata, stats = extract_incrementally(
        assets,
        embedder,
        cache,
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

    records = [record.model_dump(mode="json") for record in metadata]

    (args.output_dir / "metadata.json").write_text(
        json.dumps(records, indent=2, allow_nan=False),
        encoding="utf-8",
    )

    report = {
        **asdict(stats),
        "model_name": embedder.model_name,
        "embedding_shape": list(vectors.shape),
        "cache_namespace": cache.namespace,
        "model_configuration": configuration,
        "threads": args.threads,
        "batch_size": args.batch_size,
    }

    (args.output_dir / "extraction_report.json").write_text(
        json.dumps(report, indent=2, allow_nan=False),
        encoding="utf-8",
    )

    print("\nExtraction completed.")
    print("Model:", embedder.model_name)
    print("Embedding shape:", vectors.shape)
    print("Cache hits:", stats.cache_hits)
    print("New extractions:", stats.extracted)
    print(f"Elapsed: {stats.elapsed_seconds:.2f} seconds")


if __name__ == "__main__":
    main()
