"""Stratified CPU evaluation of LIME fidelity, stability and model-score curves."""

import argparse
import hashlib
import json
import math
import os
import platform
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np
from PIL import Image

from visual_asset_intelligence.datasets.aadb import (
    ATTRIBUTES,
    SCENE_LABELS,
    sha256_file,
)
from visual_asset_intelligence.datasets.manifest import verify_manifest
from visual_asset_intelligence.preprocessing.image import load_rgb_image
from visual_asset_intelligence.xai.visual_evaluation import (
    coefficient_stability,
    evaluate_curves,
)
from visual_asset_intelligence.xai.visual_lime import (
    explain_image,
    perturb,
    region_baseline,
    sample_masks,
    segment_image,
)

TARGETS = ("overall_score", *ATTRIBUTES)
CURVE_TARGETS = ("overall_score", "ColorHarmony", "Symmetry")
REQUESTED_REGIONS = (24, 32, 40, 56, 64, 16, 8)


def group_reference_scenes(samples):
    """Separate explicitly unlabeled assets from valid reference scene strata."""
    grouped = {label: [] for label in SCENE_LABELS}
    missing = 0
    for row in samples:
        label = row["reference_scene_label"]
        if label is None:
            missing += 1
            continue
        if label not in grouped:
            raise ValueError(f"Unknown reference scene: {label}")
        grouped[label].append(row)
    return grouped, missing


def sampling_population(samples):
    """Account for every manifest asset, including missing reference labels."""
    grouped, missing = group_reference_scenes(samples)
    counts = {label: len(rows) for label, rows in grouped.items()}
    return {
        "manifest_images": len(samples),
        "eligible_labeled_images": sum(counts.values()),
        "excluded_missing_reference_scene": missing,
        "eligible_by_scene": counts,
    }


def select_assets(samples, *, seed, scene_limit):
    """Fixed one-per-scene sample; pilot is a deterministic subset."""
    grouped, _ = group_reference_scenes(samples)

    def digest(value):
        return hashlib.sha256(f"{seed}:{value}".encode()).hexdigest()

    scenes = sorted((label for label in grouped if grouped[label]), key=digest)
    if len(scenes) < scene_limit:
        raise ValueError("Manifest has fewer populated scenes than requested.")
    return [
        min(grouped[label], key=lambda row: digest(row["asset_id"]))
        for label in scenes[:scene_limit]
    ]


def _segment(rgb, samples, seeds):
    attempts = []
    for requested in REQUESTED_REGIONS:
        attempt = {"requested": requested}
        attempts.append(attempt)
        try:
            labels = segment_image(rgb, requested=requested, method="slic")
            n = len(np.unique(labels))
            attempt["actual"] = n
            for seed in seeds:
                sample_masks(n, samples, seed)
        except ValueError as exc:
            attempt["rejected"] = str(exc)
        else:
            return labels, attempts
    raise ValueError(f"No feasible SLIC segmentation: {attempts}")


def evaluate_image(rgb, labels, predict, *, seeds, samples, steps, random_repeats):
    """Share exact pixel predictions across seeds and curves for one image."""
    start = perf_counter()
    cache = {}
    calls = []
    hits = 0

    def cached(image):
        nonlocal hits
        key = hashlib.sha256(image.tobytes()).digest()
        if key in cache:
            hits += 1
            return cache[key]
        tick = perf_counter()
        values = predict(image)
        calls.append(perf_counter() - tick)
        if tuple(values) != TARGETS or not all(
            math.isfinite(value) for value in values.values()
        ):
            raise ValueError("Unexpected predictor output.")
        cache[key] = dict(values)
        if len(calls) % 32 == 0:
            print(f"  IAQA calls: {len(calls)}", flush=True)
        return cache[key]

    n = len(np.unique(labels))
    baseline = region_baseline(rgb, labels, "region_mean")
    evidences, rows = [], []
    rng = np.random.default_rng(2027)
    random_orders = [rng.permutation(n) for _ in range(random_repeats)]
    for seed in seeds:
        tick = perf_counter()
        prior_calls = len(calls)
        prior_hits = hits
        evidence = explain_image(
            rgb,
            labels,
            cached,
            samples=samples,
            seed=seed,
            baseline_mode="region_mean",
            kernel_width=0.25,
            alpha=0.1,
        )
        evidences.append(evidence)
        rows.append(
            {
                "seed": seed,
                "fit_seconds": perf_counter() - tick,
                "fit_model_calls": len(calls) - prior_calls,
                "fit_cached_calls": hits - prior_hits,
                "train_samples": evidence.fit_count,
                "heldout_samples": samples - evidence.fit_count,
                "metrics": evidence.metrics,
                "curves": {},
            }
        )
        print(f"  Seed {seed}: LIME fitted", flush=True)
        curve_start = perf_counter()
        prior_calls = len(calls)
        prior_hits = hits
        for target in CURVE_TARGETS:
            index = evidence.targets.index(target)

            def score_mask(mask, target=target):
                image = Image.fromarray(perturb(rgb, labels, baseline, mask))
                return cached(image)[target]

            rows[-1]["curves"][target] = evaluate_curves(
                evidence.coefficients[:, index],
                score_mask,
                random_orders,
                steps=steps,
            )
        rows[-1]["curve_seconds"] = perf_counter() - curve_start
        rows[-1]["curve_model_calls"] = len(calls) - prior_calls
        rows[-1]["curve_cached_calls"] = hits - prior_hits
    stability = []
    for i, first in enumerate(evidences):
        for j in range(i + 1, len(evidences)):
            second = evidences[j]
            stability.append(
                {
                    "seeds": [seeds[i], seeds[j]],
                    "shared_masks": len(
                        {mask.tobytes() for mask in first.masks}
                        & {mask.tobytes() for mask in second.masks}
                    ),
                    "metrics": {
                        target: coefficient_stability(
                            first.coefficients[:, k], second.coefficients[:, k]
                        )
                        for k, target in enumerate(TARGETS)
                    },
                }
            )
    return {
        "regions": n,
        "region_pixel_counts": np.bincount(labels.ravel()).tolist(),
        "seeds": rows,
        "stability": stability,
        "model_calls": len(calls),
        "cached_calls": hits,
        "mean_model_call_ms": mean(calls) * 1000,
        "model_call_seconds": sum(calls),
        "elapsed_seconds": perf_counter() - start,
    }, evidences


def _stats(values):
    defined = [float(value) for value in values if value is not None]
    return {
        "mean": mean(defined) if defined else None,
        "min": min(defined) if defined else None,
        "max": max(defined) if defined else None,
        "defined_count": len(defined),
        "total_count": len(values),
    }


def summarize(records):
    """Aggregate seed/pair averages within each image, then across images."""
    successful = [row for row in records if row["status"] == "completed"]

    def across_images(extractor):
        per_image = []
        for record in successful:
            values = [value for value in extractor(record) if value is not None]
            per_image.append(mean(values) if values else None)
        return _stats(per_image)

    result = {}
    for target in TARGETS:

        def fidelity(record, name):
            return [row["metrics"][target]["heldout"][name] for row in record["seeds"]]

        def stability(record, name):
            return [row["metrics"][target][name] for row in record["stability"]]

        metrics = {
            "heldout_weighted_r2": across_images(
                lambda record: fidelity(record, "weighted_r2")
            ),
            "heldout_weighted_mae": across_images(
                lambda record: fidelity(record, "weighted_mae")
            ),
            "original_absolute_error": across_images(
                lambda record: [
                    row["metrics"][target]["original_absolute_error"]
                    for row in record["seeds"]
                ]
            ),
            "spearman_signed": across_images(
                lambda record: stability(record, "spearman_signed")
            ),
            "top_k_absolute_jaccard": across_images(
                lambda record: stability(record, "top_k_absolute_jaccard")
            ),
            "sign_agreement": across_images(
                lambda record: stability(record, "sign_agreement")
            ),
        }
        if target in CURVE_TARGETS:
            for field in ("deletion_advantage", "insertion_advantage"):
                metrics[field] = across_images(
                    lambda record, field=field: [
                        row["curves"][target][field] for row in record["seeds"]
                    ]
                )
        result[target] = metrics
    return {
        "completed_images": len(successful),
        "failed_images": sum(row["status"] == "failed" for row in records),
        "model_calls": sum(row["model_calls"] for row in successful),
        "cached_calls": sum(row["cached_calls"] for row in successful),
        "mean_model_call_ms": (
            1000
            * sum(row["model_call_seconds"] for row in successful)
            / sum(row["model_calls"] for row in successful)
            if successful
            else None
        ),
        "image_elapsed_seconds": _stats([row["elapsed_seconds"] for row in successful]),
        "targets": result,
    }


def write_report(path, report):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def run(args):
    root = Path.cwd()
    if args.output_dir.exists():
        raise FileExistsError("Choose a new output directory.")
    manifest = verify_manifest(args.manifest, root)
    population = sampling_population(manifest["samples"])
    print("Sampling population:", json.dumps(population), flush=True)
    selected = select_assets(
        manifest["samples"], seed=args.selection_seed, scene_limit=args.scene_limit
    )
    report = {
        "schema_version": 1,
        "status": "planned",
        "scope": "fixed_predicted_scene_iaqa_regression",
        "manifest_sha256": manifest["manifest_sha256"],
        "sampling_population": population,
        "selected": [
            {key: row[key] for key in ("asset_id", "filename", "reference_scene_label")}
            for row in selected
        ],
        "config": {
            "selection_seed": args.selection_seed,
            "seeds": args.seeds,
            "samples": args.samples,
            "curve_steps": args.curve_steps,
            "random_repeats": args.random_repeats,
            "random_order_seed": 2027,
            "curve_targets": list(CURVE_TARGETS),
            "segmentation": "slic",
            "requested_region_attempts": list(REQUESTED_REGIONS),
            "baseline": "region_mean",
            "kernel_width": 0.25,
            "ridge_alpha": 0.1,
            "threads": args.threads,
        },
        "records": [],
    }
    for row in selected:
        print(f"Selected: {row['reference_scene_label']} | {row['filename']}")
    if args.plan_only:
        print("PLAN VERIFIED (NO MODEL LOADING OR ARTIFACT WRITES)")
        return report

    # No model downloads, database connections, or vector index access.
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["NO_ALBUMENTATIONS_UPDATE"] = "1"
    import psutil
    import skimage
    import torch

    from visual_asset_intelligence.models.iaqa.predictor import IAQAPredictor
    from visual_asset_intelligence.models.scene.classifier import SceneClassifier

    process = psutil.Process()
    initial_available = psutil.virtual_memory().available / 1024**3
    if initial_available < 4.5:
        raise RuntimeError("Less than 4.5 GiB RAM available. Close other apps.")
    sampled_peak = process.memory_info().rss

    def sample_rss():
        nonlocal sampled_peak
        sampled_peak = max(sampled_peak, process.memory_info().rss)

    torch.set_num_threads(args.threads)
    start = perf_counter()
    classifier = SceneClassifier(checkpoint_path=args.scene_checkpoint, device="cpu")
    sample_rss()
    predictor = IAQAPredictor(checkpoint_path=args.checkpoint, device="cpu")
    sample_rss()
    report["model_load_seconds"] = perf_counter() - start
    report["runtime"] = {
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "numpy": np.__version__,
        "scikit_image": skimage.__version__,
        "model_name": predictor.model_name,
        "model_version": predictor.model_version,
        "scene_checkpoint_sha256": sha256_file(args.scene_checkpoint),
        "device": "cpu",
        "image_size": predictor.config.img_size,
        "tta_views": 2 if predictor.config.use_tta == 2 else 1,
        "calibration": {
            "a": float(predictor.calibration["a"]),
            "b": float(predictor.calibration["b"]),
        },
        "initial_available_ram_gib": initial_available,
    }
    args.output_dir.mkdir(parents=True, exist_ok=False)
    report_path = args.output_dir / "report.json"
    report["status"] = "running"
    write_report(report_path, report)
    for i, row in enumerate(selected, 1):
        print(f"[{i}/{len(selected)}] {row['filename']}", flush=True)
        record = dict(report["selected"][i - 1])
        try:
            path = root / row["relative_path"]
            if sha256_file(path) != row["asset_id"]:
                raise ValueError("Image changed after manifest verification.")
            image = load_rgb_image(path)
            rgb = np.asarray(image)
            labels, attempts = _segment(rgb, args.samples, args.seeds)
            scene = classifier.predict(image)
            sample_rss()
            record.update(
                scene=scene,
                segmentation_attempts=attempts,
                image_shape=list(rgb.shape),
            )

            def predict(perturbed, scene_index=scene["class_index"]):
                prediction = predictor.predict(perturbed, scene_index)
                sample_rss()
                if (
                    prediction["model_name"] != predictor.model_name
                    or prediction["model_version"] != predictor.model_version
                    or prediction["scene_index"] != scene_index
                    or set(prediction["attributes"]) != set(ATTRIBUTES)
                ):
                    raise ValueError("Unexpected IAQA provenance or output.")
                return {
                    "overall_score": float(prediction["overall_score"]),
                    **{key: float(prediction["attributes"][key]) for key in ATTRIBUTES},
                }

            result, evidence = evaluate_image(
                rgb,
                labels,
                predict,
                seeds=args.seeds,
                samples=args.samples,
                steps=args.curve_steps,
                random_repeats=args.random_repeats,
            )
            artifact = args.output_dir / f"{row['asset_id']}.npz"
            np.savez_compressed(
                artifact,
                segments=labels,
                masks=np.stack([entry.masks for entry in evidence]),
                predictions=np.stack([entry.predictions for entry in evidence]),
                weights=np.stack([entry.weights for entry in evidence]),
                coefficients=np.stack([entry.coefficients for entry in evidence]),
                intercepts=np.stack([entry.intercepts for entry in evidence]),
                targets=np.asarray(TARGETS),
            )
            sample_rss()
            record.update(result)
            record.update(
                status="completed",
                evidence_file=artifact.name,
                evidence_sha256=sha256_file(artifact),
            )
            print(
                f"  Completed: {result['model_calls']} model calls; "
                f"{result['elapsed_seconds']:.1f}s",
                flush=True,
            )
        except Exception as exc:
            record.update(
                status="failed", error_type=type(exc).__name__, error=str(exc)
            )
            print(f"  FAILED: {exc}", flush=True)
        report["records"].append(record)
        report["summary"] = summarize(report["records"])
        report["sampled_peak_process_rss_mib"] = sampled_peak / 1024**2
        report["elapsed_seconds"] = perf_counter() - start
        write_report(report_path, report)
    report["status"] = (
        "completed" if report["summary"]["failed_images"] == 0 else "failed"
    )
    write_report(report_path, report)
    for target in CURVE_TARGETS:
        metrics = report["summary"]["targets"][target]
        values = {key: value["mean"] for key, value in metrics.items()}
        print(target, json.dumps(values))
    print("Report:", report_path)
    if report["status"] != "completed":
        raise RuntimeError("Some visual evaluation images failed; inspect report.")
    print("VISUAL XAI EVALUATION COMPLETED (quality metrics reported separately)")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("weights/iaqa/vit_small_patch14_dinov2_multicol_best.pt"),
    )
    parser.add_argument(
        "--scene-checkpoint", type=Path, default=Path("weights/scene/best.pt")
    )
    parser.add_argument("--scene-limit", type=int, choices=range(1, 11), default=10)
    parser.add_argument("--selection-seed", type=int, default=42)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43])
    parser.add_argument("--samples", type=int, choices=(96, 128, 192, 256), default=128)
    parser.add_argument("--curve-steps", type=int, choices=range(2, 9), default=4)
    parser.add_argument("--random-repeats", type=int, choices=range(1, 6), default=2)
    parser.add_argument("--threads", type=int, choices=range(1, 9), default=4)
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()
    if (
        not 2 <= len(args.seeds) <= 5
        or len(set(args.seeds)) != len(args.seeds)
        or any(not 0 <= seed <= 2**32 - 1 for seed in args.seeds)
    ):
        parser.error("Choose 2–5 distinct unsigned 32-bit seeds.")
    run(args)


if __name__ == "__main__":
    main()
