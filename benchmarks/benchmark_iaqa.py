import argparse
import json
import statistics
import time
from pathlib import Path

import numpy as np
import psutil
import torch

from visual_asset_intelligence.ingestion.pipeline import ingest_directory
from visual_asset_intelligence.models.iaqa.predictor import IAQAPredictor
from visual_asset_intelligence.models.scene.classifier import SceneClassifier
from visual_asset_intelligence.services.iaqa_service import IAQAService


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--num-images", type=int, default=20)
    parser.add_argument("--threads", type=int, default=4)

    args = parser.parse_args()

    if args.num_images < 1 or args.threads < 1:
        parser.error("Both arguments must be positive.")

    torch.set_num_threads(args.threads)

    assets = ingest_directory(Path("data/raw/images"))[: args.num_images]

    if not assets:
        raise RuntimeError("No valid images found.")

    process = psutil.Process()

    def memory_mib():
        return process.memory_info().rss / (1024**2)

    memory_before = memory_mib()

    start = time.perf_counter()

    service = IAQAService(
        scene_classifier=SceneClassifier(),
        predictor=IAQAPredictor(),
    )

    loading_time = time.perf_counter() - start
    memory_after_loading = memory_mib()

    # Warm-up
    for _ in range(3):
        service.predict_image(assets[0].file_path)

    latencies = []
    memory_samples = [
        memory_before,
        memory_after_loading,
        memory_mib(),
    ]

    for index, asset in enumerate(assets, start=1):
        start = time.perf_counter()

        service.predict_image(asset.file_path)

        elapsed_ms = (time.perf_counter() - start) * 1000

        latencies.append(elapsed_ms)
        memory_samples.append(memory_mib())

        print(f"{index}/{len(assets)} {asset.filename}: {elapsed_ms:.2f} ms")

    mean_latency = statistics.mean(latencies)

    results = {
        "device": "cpu",
        "threads": args.threads,
        "num_images": len(assets),
        "model_load_seconds": loading_time,
        "mean_latency_ms": mean_latency,
        "median_latency_ms": statistics.median(latencies),
        "p95_latency_ms": float(np.percentile(latencies, 95)),
        "images_per_second": 1000 / mean_latency,
        "rss_before_loading_mib": memory_before,
        "rss_after_loading_mib": memory_after_loading,
        "max_sampled_rss_mib": max(memory_samples),
    }

    output_dir = Path("outputs")
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / f"benchmark_iaqa_threads_{args.threads}.json"

    output_path.write_text(
        json.dumps(results, indent=2),
        encoding="utf-8",
    )

    print(json.dumps(results, indent=2))
    print(f"Results saved to: {output_path}")


if __name__ == "__main__":
    main()
