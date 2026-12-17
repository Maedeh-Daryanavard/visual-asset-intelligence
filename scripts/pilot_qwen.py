"""Explicit local CPU text and structured-output pilot; no database or tools."""

import argparse
import json
from pathlib import Path
from threading import Event, Thread
from time import perf_counter

from visual_asset_intelligence.generation.config import GenerationSettings, ModelConfig
from visual_asset_intelligence.generation.errors import InvalidProviderOutputError
from visual_asset_intelligence.generation.providers import ProviderRegistry
from visual_asset_intelligence.generation.qwen import (
    MIN_AVAILABLE_GIB,
    MODEL_ID,
    MODEL_REVISION,
    PROVIDER_NAME,
    QwenTextProvider,
    resolve_snapshot,
)
from visual_asset_intelligence.generation.service import GenerationService
from visual_asset_intelligence.schemas.generation import (
    ChatMessage,
    GenerationOptions,
    TextGenerationRequest,
)

CASES = (
    (
        "text_summary",
        "text",
        "An image catalog contains 15 generated descriptions and 872 images. "
        "Summarize these facts in one concise sentence without adding facts.",
        None,
    ),
    (
        "json_fields",
        "json",
        'Return a JSON object with scene "landscape" and count 3.',
        {"scene": "landscape", "count": 3},
    ),
    (
        "json_extraction",
        "json",
        "An asset is named sample.jpg. Its aesthetic score is 0.75. "
        "Return the fields filename and score as JSON.",
        {"filename": "sample.jpg", "score": 0.75},
    ),
    (
        "json_boolean",
        "json",
        'Return the JSON fields "available" as false and "items" as an empty list.',
        {"available": False, "items": []},
    ),
    (
        "json_intent",
        "json",
        "Classify 'Find images of snowy mountains' into one intent: image_search, "
        "asset_details, or unknown. Return only a JSON object with key intent.",
        {"intent": "image_search"},
    ),
)


def make_service(snapshot, timeout):
    registry = ProviderRegistry()
    registry.register_text(
        PROVIDER_NAME, "local", lambda config: QwenTextProvider(config, snapshot)
    )
    return GenerationService(
        GenerationSettings(
            text=ModelConfig(
                provider=PROVIDER_NAME,
                model=MODEL_ID,
                max_output_tokens=128,
                timeout_seconds=timeout,
            )
        ),
        registry,
    )


def run(args):
    import psutil

    available = psutil.virtual_memory().available / 1024**3
    print(f"Available RAM: {available:.2f} GiB", flush=True)
    if available < MIN_AVAILABLE_GIB + 0.5:
        raise RuntimeError("Less than 4.5 GiB RAM available. Close other apps.")

    process = psutil.Process()
    initial_rss = process.memory_info().rss
    peak_rss = initial_rss
    stop = Event()

    def monitor():
        nonlocal peak_rss
        while not stop.wait(0.1):
            peak_rss = max(peak_rss, process.memory_info().rss)

    thread = Thread(target=monitor, daemon=True)
    thread.start()
    report = {
        "status": "incomplete",
        "model": MODEL_ID,
        "revision": MODEL_REVISION,
        "device": "cpu",
        "dtype": "float32",
        "threads": args.threads,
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
        snapshot_started = perf_counter()
        snapshot = resolve_snapshot(allow_download=args.allow_download)
        report["snapshot_resolution_seconds"] = perf_counter() - snapshot_started
        service = make_service(snapshot, args.timeout)
        for name, fmt, prompt, expected in CASES:
            record = {
                "case": name,
                "format": fmt,
                "prompt": prompt,
                "expected": expected,
            }
            request = TextGenerationRequest(
                messages=(ChatMessage(role="user", content=prompt),),
                options=GenerationOptions(
                    output_format=fmt, max_output_tokens=64, temperature=0
                ),
            )
            case_started = perf_counter()
            try:
                result = service.generate_text(request)
                record["response"] = result.model_dump(mode="json")
                record["format_accepted"] = True
                # JSON serialization also distinguishes booleans from integers.
                record["exact_expected_match"] = (
                    None
                    if expected is None
                    else json.dumps(result.structured, sort_keys=True)
                    == json.dumps(expected, sort_keys=True)
                )
                print(f"{name}: {result.text}", flush=True)
            except InvalidProviderOutputError:
                record["format_accepted"] = False
                record["exact_expected_match"] = False if fmt == "json" else None
                record["error"] = "InvalidProviderOutputError"
                print(f"{name}: rejected output", flush=True)
            record["wall_ms"] = (perf_counter() - case_started) * 1000
            report["records"].append(record)
        report["status"] = "completed"
    finally:
        try:
            if service is not None:
                service.close()
        finally:
            stop.set()
            thread.join()
            peak_rss = max(peak_rss, process.memory_info().rss)
            records = report["records"]
            report["summary"] = {
                "cases": len(CASES),
                "attempted_records": len(records),
                "json_cases": sum(case[1] == "json" for case in CASES),
                "json_format_accepted": sum(
                    row["format"] == "json" and row["format_accepted"]
                    for row in records
                ),
                "json_exact_expected_matches": sum(
                    row["exact_expected_match"] is True for row in records
                ),
            }
            report["sampled_peak_process_rss_mib"] = peak_rss / 1024**2
            report["initial_process_rss_mib"] = initial_rss / 1024**2
            report["elapsed_seconds"] = perf_counter() - started
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(
                json.dumps(report, indent=2, allow_nan=False) + "\n",
                encoding="utf-8",
            )
            print(json.dumps(report["summary"], indent=2))
            print(f"Peak process RSS (sampled): {peak_rss / 1024**2:.1f} MiB")
            print(f"Report: {args.output}")

    print("LLM PILOT COMPLETED (quality metrics reported separately)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4, choices=range(1, 9))
    parser.add_argument("--timeout", type=float, default=120)
    parser.add_argument("--allow-download", action="store_true")
    args = parser.parse_args()
    if not 0 < args.timeout <= 600:
        parser.error("Timeout must be within (0, 600] seconds.")
    run(args)


if __name__ == "__main__":
    main()
