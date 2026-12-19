"""Generate local visual explanations of a recorded IAQA prediction."""

import argparse
import hashlib
import json
import math
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from scripts.explain_recommendation import MAX_INPUT_BYTES, _unique_keys
from visual_asset_intelligence.datasets.aadb import ATTRIBUTES, sha256_file
from visual_asset_intelligence.datasets.manifest import verify_manifest
from visual_asset_intelligence.models.scene.labels import SCENE_TO_INDEX
from visual_asset_intelligence.preprocessing.image import load_rgb_image
from visual_asset_intelligence.schemas.recommendation import RecommendationResponse
from visual_asset_intelligence.xai.ranking import audit_response
from visual_asset_intelligence.xai.visual_lime import (
    METHOD,
    explain_image,
    render_boundaries,
    render_overlay,
    segment_image,
)

TARGETS = ("overall_score", *ATTRIBUTES)
DEFAULT_MAPS = ("overall_score", "ColorHarmony", "Symmetry")
PARITY_TOLERANCE = 1e-4


def read_target(input_path, rank):
    """Audit the original response and select its recorded IAQA evidence."""
    with input_path.open("rb") as stream:
        raw = stream.read(MAX_INPUT_BYTES + 1)
    if len(raw) > MAX_INPUT_BYTES:
        raise ValueError("Recommendation response exceeds size limit.")
    decoded = raw.decode("utf-8-sig")
    json.loads(decoded, object_pairs_hook=_unique_keys)
    response = RecommendationResponse.model_validate_json(decoded, strict=True)
    audit = audit_response(response)
    if not 1 <= rank <= len(response.results):
        raise ValueError("Rank must identify a returned recommendation.")
    item = response.results[rank - 1]
    if (
        not item.aesthetic_prediction_available
        or item.overall_aesthetic_score is None
        or item.scene_label is None
    ):
        raise ValueError("Rank does not have a recorded scene-aware IAQA prediction.")
    return item, audit["assets"][rank - 1], hashlib.sha256(raw).hexdigest()


def make_fixed_scene_predictor(predictor, item, attribution):
    """Keep the original scene and verify live/recorded prediction parity."""
    scene = SCENE_TO_INDEX[item.scene_label]
    if (
        predictor.model_name != item.aesthetic_model_name
        or predictor.model_version != item.aesthetic_model_version
    ):
        raise ValueError("Loaded checkpoint does not match the recorded IAQA model.")
    parity = {}
    calls = []

    def predict(image):
        start = time.perf_counter()
        result = predictor.predict(image, scene)
        calls.append(time.perf_counter() - start)
        if (
            result["model_version"] != item.aesthetic_model_version
            or result["model_name"] != item.aesthetic_model_name
            or result["scene_index"] != scene
        ):
            raise ValueError("Prediction provenance changed during explanation.")
        if set(result["attributes"]) != set(ATTRIBUTES):
            raise ValueError("Unexpected IAQA output attributes.")
        scores = {
            "overall_score": float(result["overall_score"]),
            **{name: float(result["attributes"][name]) for name in ATTRIBUTES},
        }
        if len(calls) == 1:
            expected = {"overall_score": item.overall_aesthetic_score}
            expected.update(
                {
                    row["attribute_name"]: row["raw_score"]
                    for row in attribution["attributes"]
                    if row["raw_score"] is not None
                }
            )
            for name, reference in expected.items():
                actual = scores[name]
                error = abs(actual - reference)
                parity[name] = {
                    "recorded": reference,
                    "live": actual,
                    "absolute_error": error,
                }
                if not math.isclose(
                    actual, reference, rel_tol=0, abs_tol=PARITY_TOLERANCE
                ):
                    raise ValueError(
                        f"Live IAQA prediction for {name} differs from stored "
                        f"evidence: {error:.8g}. Check checkpoint/runtime/scene."
                    )
            print("PASS: original prediction matches recorded evidence", flush=True)
        if len(calls) == 1 or len(calls) % 16 == 0:
            print(f"Scored perturbations: {len(calls)}", flush=True)
        return scores

    return predict, parity, calls


def make_overview(panels, path):
    """Build a compact overview without requiring matplotlib."""
    w, h = 340, 270
    cols = min(3, len(panels))
    rows = (len(panels) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * w, rows * h + 40), "#101827")
    draw = ImageDraw.Draw(sheet)
    draw.text(
        (14, 14),
        "LIME: green = positive; red = negative; scale per output",
        fill="white",
    )
    for index, (title, panel) in enumerate(panels):
        x, y = index % cols * w, 40 + index // cols * h
        thumb = panel.copy()
        thumb.thumbnail((w - 20, h - 36))
        sheet.paste(thumb, (x + (w - thumb.width) // 2, y + 22))
        draw.text((x + 10, y + 3), title, fill="white")
    sheet.save(path)


def save_outputs(output_dir, rgb, evidence, report, maps):
    """Publish a new complete directory; never replace an earlier run."""
    output_dir = Path(output_dir)
    if output_dir.exists():
        raise FileExistsError(f"Choose a new output directory: {output_dir}")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=".lime-", dir=output_dir.parent))
    try:
        original = Image.fromarray(rgb)
        boundaries = render_boundaries(rgb, evidence.segments)
        original.save(tmp / "original.png")
        boundaries.save(tmp / "regions.png")
        panels = [("Original", original), ("Segmentation", boundaries)]
        for name in maps:
            index = evidence.targets.index(name)
            image = render_overlay(
                rgb, evidence.segments, evidence.coefficients[:, index]
            )
            image.save(tmp / f"lime_{name}.png")
            panels.append((name, image))
        make_overview(panels, tmp / "overview.png")
        np.savez_compressed(
            tmp / "evidence.npz",
            segments=evidence.segments,
            masks=evidence.masks,
            predictions=evidence.predictions,
            weights=evidence.weights,
            coefficients=evidence.coefficients,
            intercepts=evidence.intercepts,
        )
        report["artifact_sha256"] = {
            path.name: sha256_file(path) for path in sorted(tmp.iterdir())
        }
        (tmp / "report.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        # Rename rather than copy to preserve a complete run on success.
        if output_dir.exists():
            raise FileExistsError(output_dir)
        tmp.rename(output_dir)
    finally:
        if tmp.exists():
            shutil.rmtree(tmp)


def run(args):
    import torch

    from visual_asset_intelligence.models.iaqa.predictor import IAQAPredictor

    if args.output_dir.exists():
        raise FileExistsError("Choose a new output directory for this experiment.")
    item, attribution, source_hash = read_target(args.input, args.rank)
    root = Path.cwd()
    manifest = verify_manifest(args.manifest, root)
    matches = [row for row in manifest["samples"] if row["asset_id"] == item.asset_id]
    if len(matches) != 1 or matches[0]["filename"] != item.filename:
        raise ValueError("Recorded asset is missing or differs from verified manifest.")
    image_path = root / matches[0]["relative_path"]
    if sha256_file(image_path) != item.asset_id:
        raise ValueError("Source image has changed.")
    if f"sha256-{sha256_file(args.checkpoint)}" != item.aesthetic_model_version:
        raise ValueError("Checkpoint hash differs from recorded prediction.")
    image = load_rgb_image(image_path)
    rgb = np.asarray(image)
    segments = segment_image(rgb, requested=args.regions, method=args.segmentation)
    n = len(np.unique(segments))
    print("Asset:", item.filename)
    print("Fixed scene:", item.scene_label, SCENE_TO_INDEX[item.scene_label])
    print("Regions:", n, "Samples:", args.samples)
    torch.set_num_threads(args.threads)
    start = time.perf_counter()
    predictor = IAQAPredictor(checkpoint_path=args.checkpoint, device="cpu")
    model_load_seconds = time.perf_counter() - start
    predict, parity, calls = make_fixed_scene_predictor(predictor, item, attribution)
    start = time.perf_counter()
    evidence = explain_image(
        rgb,
        segments,
        predict,
        samples=args.samples,
        seed=args.seed,
        baseline_mode=args.baseline,
        kernel_width=args.kernel_width,
        alpha=args.alpha,
    )
    elapsed = time.perf_counter() - start
    if len(calls) != args.samples or evidence.targets != TARGETS:
        raise RuntimeError("Unexpected prediction evidence.")
    runtime = {
        "torch": str(torch.__version__),
        "numpy": np.__version__,
        "device": "cpu",
        "threads": args.threads,
        "image_size": predictor.config.img_size,
        "tta_views": 2 if predictor.config.use_tta == 2 else 1,
        "calibration": {
            "a": float(predictor.calibration["a"]),
            "b": float(predictor.calibration["b"]),
        },
    }
    if args.segmentation == "slic":
        import skimage

        runtime["scikit_image"] = skimage.__version__
    report = {
        "schema_version": 1,
        "status": "completed",
        "method": METHOD,
        "scope": "fixed_scene_iaqa_regression",
        "asset_id": item.asset_id,
        "filename": item.filename,
        "rank": item.rank,
        "source_sha256": source_hash,
        "manifest_sha256": manifest["manifest_sha256"],
        "model_name": predictor.model_name,
        "model_version": predictor.model_version,
        "scene_label": item.scene_label,
        "scene_index": SCENE_TO_INDEX[item.scene_label],
        "scene_policy": "fixed_recorded_scene",
        "original_parity": parity,
        "parity_absolute_tolerance": PARITY_TOLERANCE,
        "image_shape": list(rgb.shape),
        "segmentation": {
            "method": args.segmentation,
            "requested_regions": args.regions,
            "actual_regions": n,
            "preview_max_edge": 336,
            "slic_compactness": 10.0 if args.segmentation == "slic" else None,
            "region_pixel_counts": np.bincount(segments.ravel()).tolist(),
        },
        "baseline": args.baseline,
        "seed": args.seed,
        "samples": args.samples,
        "train_samples": evidence.fit_count,
        "heldout_samples": args.samples - evidence.fit_count,
        "mask_policy": "unique_bernoulli_half_all_on_off_in_train",
        "kernel": "sqrt_exponential_cosine_distance",
        "kernel_width": args.kernel_width,
        "ridge_alpha": args.alpha,
        "runtime": runtime,
        "model_load_seconds": model_load_seconds,
        "explanation_seconds": elapsed,
        "mean_prediction_ms": 1000 * sum(calls) / len(calls),
        "targets": list(evidence.targets),
        "intercepts": evidence.intercepts.tolist(),
        "coefficients": evidence.coefficients.tolist(),
        "metrics": evidence.metrics,
        "visualized_targets": list(args.maps),
        "overlay_normalization": "max_abs_coefficient_per_target",
    }
    save_outputs(args.output_dir, rgb, evidence, report, args.maps)
    for name in args.maps:
        values = evidence.metrics[name]
        r2 = values["heldout"]["weighted_r2"]
        r2_display = f"{r2:.4f}" if r2 is not None else "undefined"
        print(
            f"{name}: original={values['original_prediction']:.5f}; "
            f"held-out R2={r2_display}; "
            f"MAE={values['heldout']['weighted_mae']:.5f}"
        )
    print(f"Explanation time: {elapsed:.2f}s")
    print("Report:", args.output_dir / "report.json")
    print("VISUAL LIME COMPLETED (fidelity metrics reported separately)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--rank", type=int, default=1)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("weights/iaqa/vit_small_patch14_dinov2_multicol_best.pt"),
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--segmentation", choices=("slic", "grid"), default="slic")
    parser.add_argument("--regions", type=int, default=24)
    parser.add_argument("--samples", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, choices=range(1, 9), default=4)
    parser.add_argument(
        "--baseline", choices=("region_mean", "gray"), default="region_mean"
    )
    parser.add_argument("--kernel-width", type=float, default=0.25)
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--maps", choices=TARGETS, nargs="+", default=DEFAULT_MAPS)
    args = parser.parse_args()
    if len(set(args.maps)) != len(args.maps):
        parser.error("Choose distinct map targets.")
    run(args)


if __name__ == "__main__":
    main()
