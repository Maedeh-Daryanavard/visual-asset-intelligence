"""Run an opt-in CPU VLM pilot on a reproducible manifest sample."""

import argparse
import json
import random
from pathlib import Path
from threading import Event, Thread
from time import perf_counter

from visual_asset_intelligence.datasets.manifest import verify_manifest
from visual_asset_intelligence.generation.config import GenerationSettings, ModelConfig
from visual_asset_intelligence.generation.image_input import ImageInput
from visual_asset_intelligence.generation.providers import ProviderRegistry
from visual_asset_intelligence.generation.service import GenerationService
from visual_asset_intelligence.generation.smolvlm import (
    IMAGE_EDGE,
    MODEL_ID,
    MODEL_REVISION,
    PROVIDER_NAME,
    SmolVLMProvider,
    resolve_snapshot,
)
from visual_asset_intelligence.schemas.generation import (
    GenerationOptions,
    VisionGenerationRequest,
)

PROMPT = (
    "Describe the visible contents of this photograph in one concise sentence. "
    "Mention the main subject and setting. Do not invent details."
)
MIN_AVAILABLE_GIB = 3.5


def select_samples(manifest, limit, seed):
    if not 1 <= limit <= min(20, len(manifest["samples"])):
        raise ValueError("Pilot limit must be within 1-20 and manifest size.")
    return random.Random(seed).sample(manifest["samples"], limit)


def make_service(snapshot, timeout):
    registry = ProviderRegistry()
    registry.register_vision(
        PROVIDER_NAME, "local", lambda config: SmolVLMProvider(config, snapshot)
    )
    settings = GenerationSettings(
        vision=ModelConfig(
            provider=PROVIDER_NAME,
            model=MODEL_ID,
            max_output_tokens=128,
            timeout_seconds=timeout,
        )
    )
    return GenerationService(settings, registry)


def run(args):
    import psutil

    manifest = verify_manifest(args.manifest, Path("."))
    samples = select_samples(manifest, args.limit, args.seed)
    available = psutil.virtual_memory().available / 1024**3
    print(f"Available RAM: {available:.2f} GiB", flush=True)
    if available < MIN_AVAILABLE_GIB:
        raise RuntimeError(
            "Less than 3.5 GiB RAM available. Close other apps and retry."
        )

    process = psutil.Process()
    initial_rss = process.memory_info().rss
    peak_rss = initial_rss
    stop = Event()

    def monitor():
        nonlocal peak_rss
        while not stop.wait(0.1):
            peak_rss = max(peak_rss, process.memory_info().rss)

    monitor_thread = Thread(target=monitor, daemon=True)
    monitor_thread.start()

    report = {
        "status": "incomplete",
        "model": MODEL_ID,
        "revision": MODEL_REVISION,
        "device": "cpu",
        "dtype": "float32",
        "processor_longest_edge": IMAGE_EDGE,
        "threads": args.threads,
        "manifest_sha256": manifest["manifest_sha256"],
        "seed": args.seed,
        "sample_count": len(samples),
        "prompt": PROMPT,
        "initial_available_ram_gib": available,
        "records": [],
    }
    service = None
    started = perf_counter()
    try:
        import torch
        import transformers

        torch.set_num_threads(args.threads)
        report["torch_version"] = torch.__version__
        report["transformers_version"] = transformers.__version__
        print(f"Resolving pinned model: {MODEL_ID}", flush=True)
        download_start = perf_counter()
        snapshot = resolve_snapshot(allow_download=args.allow_download)
        report["snapshot_resolution_seconds"] = perf_counter() - download_start
        service = make_service(snapshot, args.timeout)
        request = VisionGenerationRequest(
            prompt=PROMPT,
            options=GenerationOptions(max_output_tokens=64, temperature=0),
        )

        for index, sample in enumerate(samples, start=1):
            path = Path(sample["relative_path"])
            if path.stat().st_size > 25 * 1024 * 1024:
                raise ValueError("Sample exceeds the image byte limit.")
            image = ImageInput(path.read_bytes())
            result = service.generate_vision(request, image)
            report["records"].append(
                {
                    "asset_id": sample["asset_id"],
                    "filename": sample["filename"],
                    "cold_adapter": index == 1,
                    "response": result.model_dump(mode="json"),
                }
            )
            print(f"[{index}/{len(samples)}] {sample['filename']}", flush=True)
            print(f"Caption: {result.text}", flush=True)
            print(f"Elapsed: {result.elapsed_ms / 1000:.2f}s", flush=True)

        report["status"] = "passed"
    finally:
        try:
            if service is not None:
                service.close()
        finally:
            stop.set()
            monitor_thread.join()
            peak_rss = max(peak_rss, process.memory_info().rss)
            report["sampled_peak_process_rss_mib"] = peak_rss / 1024**2
            report["initial_process_rss_mib"] = initial_rss / 1024**2
            report["elapsed_seconds"] = perf_counter() - started
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(
                json.dumps(report, indent=2, allow_nan=False) + "\n",
                encoding="utf-8",
            )
            print(f"Peak process RSS (sampled): {peak_rss / 1024**2:.1f} MiB")
            print(f"Report: {args.output}")

    print("VLM PILOT EXECUTION PASSED")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=4, choices=range(1, 9))
    parser.add_argument("--timeout", type=float, default=120)
    parser.add_argument(
        "--allow-download",
        action="store_true",
        help="Permit downloading the pinned model and tokenizer files.",
    )
    args = parser.parse_args()
    if not 0 < args.timeout <= 600:
        parser.error("Timeout must be within (0, 600] seconds.")
    run(args)


if __name__ == "__main__":
    main()
