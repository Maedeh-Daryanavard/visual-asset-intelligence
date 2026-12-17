"""Generate and review scene-balanced metadata without modifying any database."""

import argparse
import base64
import hashlib
import html
import json
from io import BytesIO
from pathlib import Path
from threading import Event, Thread
from time import perf_counter

from PIL import Image

from visual_asset_intelligence.datasets.manifest import verify_manifest
from visual_asset_intelligence.generation.config import GenerationSettings, ModelConfig
from visual_asset_intelligence.generation.image_input import (
    MAX_IMAGE_BYTES,
    ImageInput,
)
from visual_asset_intelligence.generation.service import GenerationService
from visual_asset_intelligence.generation.smolvlm import (
    IMAGE_EDGE,
    MODEL_500_ID,
    MODEL_ID,
    PROVIDER_NAME,
    get_model_revision,
    prepare_image,
    resolve_snapshot,
)
from visual_asset_intelligence.generation.visual_metadata import (
    PROMPT_VERSION,
    PROMPTS,
    extract_metadata,
    select_scene_samples,
)


def thumbnail_uri(image: ImageInput) -> str:
    with prepare_image(image) as pixels:
        pixels.thumbnail((320, 320), Image.Resampling.LANCZOS)
        buffer = BytesIO()
        pixels.save(buffer, format="JPEG", quality=80)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return "data:image/jpeg;base64," + encoded


def write_review(path, records, thumbnails):
    """Produce a self-contained, offline contact sheet for human review."""
    rows = []
    for record, thumbnail in zip(records, thumbnails, strict=True):
        metadata = record["metadata"]
        filename = html.escape(record["filename"])
        reference = html.escape(record["reference_scene_label"])
        predicted = html.escape(metadata["scene_label"] or "Unresolved")
        scene_status = html.escape(metadata["scene_status"])
        object_status = html.escape(metadata["objects_status"])
        caption = html.escape(metadata["caption"])
        objects = html.escape(", ".join(metadata["objects"]) or "Unresolved")
        raw_scene = html.escape(metadata["scene_response"]["text"])
        raw_objects = html.escape(metadata["objects_response"]["text"])
        rows.append(
            f'<article><img src="{thumbnail}" alt="{filename}">'
            f"<div><h2>{filename}</h2><p><b>Caption:</b> {caption}</p>"
            f"<p><b>Reference scene:</b> {reference} | "
            f"<b>VLM scene:</b> {predicted} ({scene_status})</p>"
            f"<p><b>Objects:</b> {objects} ({object_status})</p>"
            "<details><summary>Raw model outputs</summary>"
            f"<p>Scene: {raw_scene}</p><p>Objects: {raw_objects}</p>"
            "</details></div></article>"
        )
    header = """<!doctype html>
<html lang="en"><meta charset="utf-8">
<title>Visual metadata pilot review</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
body{font-family:system-ui,sans-serif;max-width:1100px;margin:32px auto;
padding:0 20px;background:#f6f7f9;color:#18212b}
article{display:grid;grid-template-columns: minmax(140px,320px) 1fr;
gap:24px;padding:20px;margin:12px 0;background:white;border:1px solid #dfe3e8;
border-radius:8px;align-items:start}
img{max-width:100%;height:auto;border-radius:4px}h2{font-size:15px;
overflow-wrap:anywhere;margin-top:0}p{line-height:1.55}
@media(max-width:600px){article{grid-template-columns:1fr}}
</style>
<h1>VLM metadata pilot — human review</h1>
<p>Inspect each photograph against its caption, objects and scene prediction.
A parsed field is not necessarily factually correct. Reference scene labels
are independent annotations, not prompts to the model.</p>
"""
    path.write_text(header + "\n".join(rows) + "\n</html>\n", encoding="utf-8")


def summarize(records):
    total = len(records)
    accepted = sum(item["metadata"]["scene_status"] == "accepted" for item in records)
    correct = sum(
        item["metadata"]["scene_label"] == item["reference_scene_label"]
        for item in records
    )
    objects = sum(item["metadata"]["objects_status"] == "accepted" for item in records)
    return {
        "completed_images": total,
        "scene_format_accepted": accepted,
        "scene_exact_reference_matches": correct,
        "scene_match_fraction_all_completed": correct / total if total else None,
        "scene_match_fraction_accepted": correct / accepted if accepted else None,
        "objects_format_accepted": objects,
    }


def run(args):
    import psutil

    model_id = MODEL_ID if args.model == "256m" else MODEL_500_ID
    minimum_ram = 3.5 if args.model == "256m" else 4.5
    available = psutil.virtual_memory().available / 1024**3
    print(f"Available RAM: {available:.2f} GiB", flush=True)
    if available < minimum_ram:
        raise RuntimeError(f"Less than {minimum_ram} GiB RAM available.")

    manifest = verify_manifest(args.manifest, Path("."))
    excluded = 0
    heldout_sha256 = None
    if args.heldout_manifest is not None:
        if manifest["split"] != "validation":
            raise ValueError(
                "Model selection with a held-out manifest requires validation."
            )
        heldout = verify_manifest(args.heldout_manifest, Path("."))
        if heldout["split"] != "test":
            raise ValueError("The held-out manifest must be a test split.")
        heldout_sha256 = heldout["manifest_sha256"]
        test_ids = {sample["asset_id"] for sample in heldout["samples"]}
        retained = [
            sample
            for sample in manifest["samples"]
            if sample["asset_id"] not in test_ids
        ]
        excluded = len(manifest["samples"]) - len(retained)
        selection_manifest = dict(manifest, samples=retained)
    else:
        selection_manifest = manifest
    samples = select_scene_samples(selection_manifest, args.per_scene, args.seed)
    settings = GenerationSettings(
        vision=ModelConfig(provider=PROVIDER_NAME, model=model_id)
    )
    service = GenerationService(settings)
    process = psutil.Process()
    initial_rss = process.memory_info().rss
    peak_rss = initial_rss
    stop = Event()

    def monitor():
        nonlocal peak_rss
        while not stop.wait(0.1):
            peak_rss = max(peak_rss, process.memory_info().rss)

    monitor_thread = Thread(target=monitor, daemon=True)
    report = {
        "status": "incomplete",
        "model": model_id,
        "model_revision": get_model_revision(model_id),
        "prompt_version": PROMPT_VERSION,
        "device": "cpu",
        "dtype": "float32",
        "processor_longest_edge": IMAGE_EDGE,
        "manifest_sha256": manifest["manifest_sha256"],
        "split": manifest["split"],
        "heldout_content_excluded": excluded,
        "heldout_manifest_sha256": heldout_sha256,
        "seed": args.seed,
        "per_scene": args.per_scene,
        "expected_images": len(samples),
        "threads": args.threads,
        "initial_available_ram_gib": available,
        "prompts": PROMPTS,
        "records": [],
    }
    thumbnails = []
    args.output.parent.mkdir(parents=True, exist_ok=True)
    started = perf_counter()
    monitor_thread.start()
    try:
        import torch
        import transformers

        torch.set_num_threads(args.threads)
        report["torch_version"] = torch.__version__
        report["transformers_version"] = transformers.__version__
        snapshot_started = perf_counter()
        if args.allow_download:
            print(f"Resolving model: {model_id}", flush=True)
            resolve_snapshot(model_id=model_id, allow_download=True)
        report["explicit_snapshot_resolution_seconds"] = (
            perf_counter() - snapshot_started
        )

        for index, sample in enumerate(samples, start=1):
            with Path(sample["relative_path"]).open("rb") as file:
                image = ImageInput(file.read(MAX_IMAGE_BYTES + 1))
            if hashlib.sha256(image.data).hexdigest() != sample["asset_id"]:
                raise ValueError("Manifest image content changed during extraction.")
            metadata = extract_metadata(service, image)
            thumbnail = thumbnail_uri(image)
            record = {
                "filename": sample["filename"],
                "reference_scene_label": sample["reference_scene_label"],
                "scene_label_source": sample["scene_label_source"],
                "metadata": metadata.model_dump(mode="json"),
            }
            report["records"].append(record)
            thumbnails.append(thumbnail)
            print(
                f"[{index}/{len(samples)}] Reference={record['reference_scene_label']} "
                f"VLM={metadata.scene_label or metadata.scene_status}\n"
                f"  Caption: {metadata.caption}\n"
                f"  Objects: {', '.join(metadata.objects) or metadata.objects_status}",
                flush=True,
            )
        report["status"] = "passed"
    finally:
        try:
            service.close()
        finally:
            stop.set()
            monitor_thread.join()
            peak_rss = max(peak_rss, process.memory_info().rss)
            report["initial_process_rss_mib"] = initial_rss / 1024**2
            report["sampled_peak_process_rss_mib"] = peak_rss / 1024**2
            report["elapsed_seconds"] = perf_counter() - started
            report["summary"] = summarize(report["records"])
            args.output.write_text(
                json.dumps(report, indent=2, allow_nan=False) + "\n",
                encoding="utf-8",
            )
            review_path = args.output.with_suffix(".html")
            write_review(review_path, report["records"], thumbnails)
            print(json.dumps(report["summary"], indent=2), flush=True)
            print(f"Peak process RSS (sampled): {peak_rss / 1024**2:.1f} MiB")
            print(f"Report: {args.output}")
            print(f"Review: {review_path}")

    print("VISUAL METADATA EXTRACTION COMPLETED")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--per-scene", type=int, default=1, choices=range(1, 6))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=4, choices=range(1, 9))
    parser.add_argument("--model", choices=("256m", "500m"), default="256m")
    parser.add_argument("--heldout-manifest", type=Path)
    parser.add_argument("--allow-download", action="store_true")
    args = parser.parse_args()
    if args.output.suffix.lower() != ".json":
        parser.error("Output must have a .json extension.")
    run(args)


if __name__ == "__main__":
    main()
