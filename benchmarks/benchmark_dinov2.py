"""Benchmark DINOv2 inference on CPU."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import psutil
import torch

from visual_asset_intelligence.embeddings.dinov2 import DINOv2Embedder
from visual_asset_intelligence.ingestion.pipeline import ingest_directory
from visual_asset_intelligence.preprocessing.image import load_rgb_image


def memory_mb() -> float:
    """Return current process resident memory in MiB."""

    return psutil.Process().memory_info().rss / (1024**2)


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path("data/raw/images"),
    )

    parser.add_argument(
        "--num-images",
        type=int,
        default=20,
    )

    parser.add_argument(
        "--threads",
        type=int,
        default=4,
    )

    args = parser.parse_args()

    if args.num_images <= 0 or args.threads <= 0:
        parser.error("Image count and thread count must be positive.")

    torch.set_num_threads(args.threads)

    assets = ingest_directory(args.input_dir)
    assets = assets[: args.num_images]

    if not assets:
        raise RuntimeError("No valid images found.")

    initial_memory = memory_mb()

    start = time.perf_counter()

    embedder = DINOv2Embedder()

    loading_time = time.perf_counter() - start

    loaded_memory = memory_mb()

    warmup_image = load_rgb_image(assets[0].file_path)

    for _ in range(3):
        embedder.embed_images([warmup_image])

    latencies = []
    sampled_memory = [loaded_memory, memory_mb()]

    for asset in assets:
        image = load_rgb_image(asset.file_path)

        start = time.perf_counter()

        embedder.embed_images([image])

        elapsed = time.perf_counter() - start

        latencies.append(elapsed)
        sampled_memory.append(memory_mb())

    latency_ms = np.asarray(latencies) * 1000

    results = {
        "model": embedder.model_name,
        "device": "cpu",
        "torch_version": torch.__version__,
        "cpu_threads": args.threads,
        "batch_size": 1,
        "num_images": len(assets),
        "embedding_dim": embedder.embedding_dim,
        "model_loading_seconds": round(loading_time, 4),
        "mean_latency_ms": round(float(latency_ms.mean()), 4),
        "median_latency_ms": round(float(np.median(latency_ms)), 4),
        "p95_latency_ms": round(float(np.percentile(latency_ms, 95)), 4),
        "throughput_images_per_second": round(len(assets) / sum(latencies), 4),
        "initial_memory_mib": round(initial_memory, 2),
        "loaded_memory_mib": round(loaded_memory, 2),
        "max_sampled_memory_mib": round(max(sampled_memory), 2),
    }

    output_path = Path(f"outputs/benchmark_dinov2_threads_{args.threads}.json")

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path.write_text(
        json.dumps(results, indent=2),
        encoding="utf-8",
    )

    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
