"""Compare typed validation and semantic matching on fixed synthetic cases."""

import argparse
import json
from pathlib import Path
from statistics import mean
from threading import Event, Thread
from time import perf_counter
from typing import Annotated, Literal

from pydantic import Field, FiniteFloat, StringConstraints

from scripts.pilot_qwen import CASES, make_service
from visual_asset_intelligence.generation.errors import InvalidProviderOutputError
from visual_asset_intelligence.generation.qwen import (
    MIN_AVAILABLE_GIB,
    MODEL_ID,
    MODEL_REVISION,
    resolve_snapshot,
)
from visual_asset_intelligence.schemas.generation import (
    ChatMessage,
    GenerationOptions,
    TextGenerationRequest,
)
from visual_asset_intelligence.schemas.structured_generation import (
    StrictStructuredModel,
)


class SceneCount(StrictStructuredModel):
    scene: Annotated[str, StringConstraints(min_length=1, max_length=40)]
    count: int = Field(ge=0, le=10_000)


class AssetScore(StrictStructuredModel):
    filename: Annotated[
        str, StringConstraints(min_length=1, max_length=255, pattern=r"^[^/\\]+$")
    ]
    score: FiniteFloat = Field(ge=0.0, le=1.0)


class Availability(StrictStructuredModel):
    available: bool
    items: list[Annotated[str, StringConstraints(min_length=1, max_length=80)]] = Field(
        max_length=10
    )


class Intent(StrictStructuredModel):
    intent: Literal["image_search", "asset_details", "unknown"]


SCHEMAS = (SceneCount, AssetScore, Availability, Intent)
# Repeat original baseline for regression, then independent prompts not used
# in the previous format diagnostics. These are small engineering checks.
HELD_OUT = (
    (
        "new_fields",
        'Return a JSON object with scene "cityscape" and count 2.',
        {"scene": "cityscape", "count": 2},
    ),
    (
        "new_extraction",
        "An asset is named photo_02.jpg. Its aesthetic score is 0.42. "
        "Return the fields filename and score as JSON.",
        {"filename": "photo_02.jpg", "score": 0.42},
    ),
    (
        "new_boolean",
        'Return the JSON fields "available" as true and "items" as a list '
        'containing exactly one string "tree".',
        {"available": True, "items": ["tree"]},
    ),
    (
        "new_intent",
        "Classify 'Show me the details for an existing image' into one intent: "
        "image_search, asset_details, or unknown. Return only a JSON object "
        "with key intent.",
        {"intent": "asset_details"},
    ),
)


def ordered_cases():
    original = [row for row in CASES if row[1] == "json"]
    for row, schema in zip(original, SCHEMAS, strict=True):
        name, _, prompt, expected = row
        yield "regression", name, prompt, expected, schema
    for row, schema in zip(HELD_OUT, SCHEMAS, strict=True):
        name, prompt, expected = row
        yield "held_out", name, prompt, expected, schema


def summarize(records):
    summary = {}
    for scope in ("regression", "held_out"):
        rows = [row for row in records if row["scope"] == scope]
        latencies = [row["wall_ms"] for row in rows]
        summary[scope] = {
            "attempted": len(rows),
            "schema_accepted": sum(row["schema_accepted"] for row in rows),
            "exact_expected": sum(row["exact_expected_match"] for row in rows),
            "single_json_fence": sum(
                row.get("envelope") == "single_json_fence" for row in rows
            ),
            "mean_wall_ms": mean(latencies) if latencies else None,
        }
    return summary


def run(args):
    import psutil

    available = psutil.virtual_memory().available / 1024**3
    print(f"Available RAM: {available:.2f} GiB", flush=True)
    if available < MIN_AVAILABLE_GIB + 0.5:
        raise RuntimeError("Less than 4.5 GiB RAM available. Close other apps.")

    process = psutil.Process()
    peak = process.memory_info().rss
    stop = Event()

    def monitor():
        nonlocal peak
        while not stop.wait(0.1):
            peak = max(peak, process.memory_info().rss)

    thread = Thread(target=monitor, daemon=True)
    thread.start()
    report = {
        "status": "incomplete",
        "model": MODEL_ID,
        "revision": MODEL_REVISION,
        "device": "cpu",
        "dtype": "float32",
        "threads": args.threads,
        "allow_single_json_fence": True,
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
        snapshot = resolve_snapshot(allow_download=False)
        service = make_service(snapshot, args.timeout)
        for scope, name, prompt, expected, schema in ordered_cases():
            req = TextGenerationRequest(
                messages=(ChatMessage(role="user", content=prompt),),
                options=GenerationOptions(
                    output_format="json", max_output_tokens=64, temperature=0
                ),
            )
            record = {
                "scope": scope,
                "case": name,
                "prompt": prompt,
                "expected": expected,
                "schema": schema.__name__,
            }
            case_started = perf_counter()
            try:
                result = service.generate_typed_text(
                    req, schema, allow_single_json_fence=True
                )
                payload = result.payload.model_dump(mode="json")
                record.update(
                    {
                        "schema_accepted": True,
                        "exact_expected_match": (
                            json.dumps(payload, sort_keys=True)
                            == json.dumps(expected, sort_keys=True)
                        ),
                        "payload": payload,
                        "envelope": result.envelope,
                        "response": result.response.model_dump(mode="json"),
                    }
                )
                print(f"{scope}/{name}: {payload!r}", flush=True)
            except InvalidProviderOutputError as exc:
                record.update(
                    {
                        "schema_accepted": False,
                        "exact_expected_match": False,
                        "error": str(exc),
                    }
                )
                print(f"{scope}/{name}: rejected ({exc})", flush=True)
            record["wall_ms"] = (perf_counter() - case_started) * 1000
            report["records"].append(record)
            print(f"  Exact match: {record['exact_expected_match']}", flush=True)
        report["status"] = "completed"
    finally:
        try:
            if service is not None:
                service.close()
        finally:
            stop.set()
            thread.join()
            peak = max(peak, process.memory_info().rss)
            report["summary"] = summarize(report["records"])
            report["sampled_peak_process_rss_mib"] = peak / 1024**2
            report["elapsed_seconds"] = perf_counter() - started
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(
                json.dumps(report, indent=2, allow_nan=False) + "\n",
                encoding="utf-8",
            )
            print(json.dumps(report["summary"], indent=2))
            print(f"Peak process RSS (sampled): {peak / 1024**2:.1f} MiB")
            print(f"Report: {args.output}")
    print("TYPED GENERATION EVALUATION COMPLETED (quality reported separately)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=4, choices=range(1, 9))
    parser.add_argument("--timeout", type=float, default=120)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not 0 < args.timeout <= 600:
        parser.error("Timeout must be within (0, 600] seconds.")
    run(args)


if __name__ == "__main__":
    main()
