"""Diagnose raw local LLM responses without relaxing production validation."""

import argparse
import json
import re
from pathlib import Path
from threading import Event, Thread
from time import perf_counter

from scripts.pilot_qwen import CASES
from visual_asset_intelligence.generation.config import ModelConfig
from visual_asset_intelligence.generation.errors import InvalidProviderOutputError
from visual_asset_intelligence.generation.qwen import (
    MIN_AVAILABLE_GIB,
    MODEL_ID,
    MODEL_REVISION,
    PROVIDER_NAME,
    QwenTextProvider,
    resolve_snapshot,
)
from visual_asset_intelligence.generation.service import _parse_object
from visual_asset_intelligence.schemas.generation import (
    ChatMessage,
    GenerationOptions,
    TextGenerationRequest,
)

VARIANTS = ("baseline", "few_shot")
# A whole, single Markdown fence is a diagnostic category only.
# No search for embedded objects, repair, eval or execution.
FENCE = re.compile(
    r"\s*```(?:json)?[ \t]*\r?\n(.*?)\r?\n```[ \t]*\s*", re.IGNORECASE | re.DOTALL
)


def assess_json(raw, expected):
    """Distinguish production parser acceptance, envelope and semantic match."""
    mode = "strict_object"
    try:
        value = _parse_object(raw)
    except InvalidProviderOutputError:
        match = FENCE.fullmatch(raw)
        if match:
            try:
                value = _parse_object(match.group(1))
                mode = "single_json_fence"
            except InvalidProviderOutputError:
                value = None
                mode = "rejected"
        else:
            value = None
            mode = "rejected"

    exact = value is not None and (
        json.dumps(value, sort_keys=True, allow_nan=False)
        == json.dumps(expected, sort_keys=True, allow_nan=False)
    )
    return {
        "format": mode,
        "strict_accepted": mode == "strict_object",
        "envelope_accepted": mode != "rejected",
        "strict_exact_expected_match": mode == "strict_object" and exact,
        "envelope_exact_expected_match": exact,
        "parsed_object": value,
    }


def build_request(prompt, fmt, variant):
    """Use the original inputs and budgets, changing only prompting."""
    if variant not in VARIANTS:
        raise ValueError("Unsupported diagnostic prompt variant.")
    messages = []
    if variant == "few_shot":
        if fmt == "json":
            messages.extend(
                [
                    ChatMessage(
                        role="system",
                        content="Copy only requested information. Follow the example.",
                    ),
                    ChatMessage(
                        role="user",
                        content='Return city "Delft" and active true as JSON.',
                    ),
                    ChatMessage(
                        role="assistant",
                        content='{"city":"Delft","active":true}',
                    ),
                ]
            )
        else:
            messages.append(
                ChatMessage(
                    role="system",
                    content=(
                        "Repeat only the stated facts in one short sentence. "
                        "Do not compute a total or invent any number."
                    ),
                )
            )
    messages.append(ChatMessage(role="user", content=prompt))
    return TextGenerationRequest(
        messages=tuple(messages),
        options=GenerationOptions(
            output_format=fmt, max_output_tokens=64, temperature=0
        ),
    )


def summarize(records):
    result = {}
    for variant in VARIANTS:
        rows = [
            row["assessment"]
            for row in records
            if row["variant"] == variant and row["output_format"] == "json"
        ]
        result[variant] = {
            "json_attempted": len(rows),
            "strict_accepted": sum(row["strict_accepted"] for row in rows),
            "single_json_fence": sum(
                row["format"] == "single_json_fence" for row in rows
            ),
            "envelope_accepted": sum(row["envelope_accepted"] for row in rows),
            "strict_exact": sum(row["strict_exact_expected_match"] for row in rows),
            "envelope_exact": sum(row["envelope_exact_expected_match"] for row in rows),
        }
    return result


def run(args):
    import psutil

    available = psutil.virtual_memory().available / 1024**3
    print(f"Available RAM: {available:.2f} GiB", flush=True)
    if available < MIN_AVAILABLE_GIB + 0.5:
        raise RuntimeError("Less than 4.5 GiB RAM available. Close other apps.")

    process = psutil.Process()
    peak_rss = process.memory_info().rss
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
        "max_output_tokens": 64,
        "initial_available_ram_gib": available,
        "records": [],
    }
    provider = None
    started = perf_counter()
    try:
        import torch
        import transformers

        torch.set_num_threads(args.threads)
        report["torch_version"] = torch.__version__
        report["transformers_version"] = transformers.__version__
        snapshot = resolve_snapshot(allow_download=False)
        load_started = perf_counter()
        provider = QwenTextProvider(
            ModelConfig(
                provider=PROVIDER_NAME,
                model=MODEL_ID,
                max_output_tokens=128,
                timeout_seconds=args.timeout,
            ),
            snapshot,
        )
        report["model_load_seconds"] = perf_counter() - load_started
        for variant in VARIANTS:
            for name, fmt, prompt, expected in CASES:
                request = build_request(prompt, fmt, variant)
                case_started = perf_counter()
                # Diagnostic-only path on fixed synthetic prompts.
                # Never expose unvalidated text as a successful service response.
                output = provider.generate(request, timeout_seconds=args.timeout)
                assessment = (
                    assess_json(output.text, expected) if fmt == "json" else None
                )
                row = {
                    "variant": variant,
                    "case": name,
                    "output_format": fmt,
                    "request": request.model_dump(mode="json"),
                    "expected": expected,
                    "raw_output": output.text,
                    "usage": output.usage.model_dump(mode="json"),
                    "elapsed_ms": (perf_counter() - case_started) * 1000,
                    "assessment": assessment,
                }
                report["records"].append(row)
                print(f"{variant}/{name}: {output.text!r}", flush=True)
                if assessment is not None:
                    print(
                        f"  Format: {assessment['format']}; "
                        f"strict exact: {assessment['strict_exact_expected_match']}; "
                        f"envelope exact: "
                        f"{assessment['envelope_exact_expected_match']}",
                        flush=True,
                    )
        report["status"] = "completed"
    finally:
        try:
            if provider is not None:
                provider.close()
        finally:
            stop.set()
            thread.join()
            peak_rss = max(peak_rss, process.memory_info().rss)
            report["summary"] = summarize(report["records"])
            report["sampled_peak_process_rss_mib"] = peak_rss / 1024**2
            report["elapsed_seconds"] = perf_counter() - started
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(
                json.dumps(report, indent=2, allow_nan=False) + "\n",
                encoding="utf-8",
            )
            print(json.dumps(report["summary"], indent=2))
            print(f"Peak process RSS (sampled): {peak_rss / 1024**2:.1f} MiB")
            print(f"Report: {args.output}")

    print("DIAGNOSTIC COMPLETED (no tool executions)")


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
