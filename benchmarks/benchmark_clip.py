"""Benchmark CLIP inference on CPU."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import psutil
import torch

from visual_asset_intelligence.embeddings.clip import CLIPEmbedder
from visual_asset_intelligence.ingestion.pipeline import ingest_directory
from visual_asset_intelligence.preprocessing.image import load_rgb_image


def summarize_latency(values: list[float]) -> dict:
    """Summarize measured latency in milliseconds."""

    return {
        "mean_ms": float(np.mean(values)),
        "median_ms": float(np.median(values)),
        "p95_ms": float(np.percentile(values, 95)),
    }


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

    parser.add_argument(
        "--batch-size",
        type=int,
        default=4,
    )

    args = parser.parse_args()

    if (
        min(
            args.num_images,
            args.threads,
            args.batch_size,
        )
        < 1
    ):
        parser.error("Numeric arguments must be positive.")

    torch.set_num_threads(args.threads)

    assets = ingest_directory(args.input_dir)[: args.num_images]

    if not assets:
        parser.error("No valid images found.")

    process = psutil.Process()

    def memory_mib() -> float:
        return process.memory_info().rss / (1024**2)

    rss_before = memory_mib()

    print("Loading CLIP model...")

    start = time.perf_counter()

    embedder = CLIPEmbedder()

    model_load_seconds = time.perf_counter() - start

    rss_after_load = memory_mib()

    image_latencies = []
    text_latencies = []
    rss_samples = [rss_after_load]

    prompts = [
        "A beautiful landscape",
        "A modern architectural building",
        "An indoor photograph",
        "A photograph of an animal",
        "A city street at night",
    ]

    print("Running warm-up...")

    warmup_image = load_rgb_image(assets[0].file_path)

    try:
        for _ in range(3):
            embedder.embed_images([warmup_image])
            embedder.embed_text(prompts[0])
    finally:
        warmup_image.close()

    rss_samples.append(memory_mib())

    print("Benchmarking single-image inference...")

    for index, asset in enumerate(assets, start=1):
        image = load_rgb_image(asset.file_path)

        try:
            start = time.perf_counter()

            embedder.embed_images([image])

            elapsed = time.perf_counter() - start

            image_latencies.append(elapsed * 1000)
            rss_samples.append(memory_mib())

            print(f"Image {index}/{len(assets)}: {elapsed * 1000:.2f} ms")

        finally:
            image.close()

    print("Benchmarking text inference...")

    for prompt in prompts * 4:
        start = time.perf_counter()

        embedder.embed_text(prompt)

        elapsed = time.perf_counter() - start

        text_latencies.append(elapsed * 1000)
        rss_samples.append(memory_mib())

    print("Benchmarking batch inference...")

    batch_total_seconds = 0.0

    for offset in range(
        0,
        len(assets),
        args.batch_size,
    ):
        batch = assets[offset : offset + args.batch_size]

        images = []

        try:
            for asset in batch:
                images.append(load_rgb_image(asset.file_path))

            start = time.perf_counter()

            embedder.embed_images(images)

            batch_total_seconds += time.perf_counter() - start

            rss_samples.append(memory_mib())

        finally:
            for image in images:
                image.close()

    results = {
        "model": embedder.model_name,
        "device": "cpu",
        "threads": args.threads,
        "batch_size": args.batch_size,
        "num_images": len(assets),
        "num_text_queries": len(text_latencies),
        "embedding_dim": embedder.embedding_dim,
        "model_load_seconds": model_load_seconds,
        "image_latency": summarize_latency(image_latencies),
        "text_latency": summarize_latency(text_latencies),
        "single_image_throughput": float(1000 / np.mean(image_latencies)),
        "batch_image_throughput": (len(assets) / batch_total_seconds),
        "rss_before_loading_mib": rss_before,
        "rss_after_loading_mib": rss_after_load,
        "max_sampled_rss_mib": max(rss_samples),
    }

    output_dir = Path("outputs")

    output_dir.mkdir(exist_ok=True)

    output_path = output_dir / (
        f"benchmark_clip_threads_{args.threads}_batch_{args.batch_size}.json"
    )

    output_path.write_text(
        json.dumps(results, indent=2),
        encoding="utf-8",
    )

    print("\nBenchmark results:")
    print(json.dumps(results, indent=2))
    print(f"\nSaved to: {output_path}")


if __name__ == "__main__":
    main()
