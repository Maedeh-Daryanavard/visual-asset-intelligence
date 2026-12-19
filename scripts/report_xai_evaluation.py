"""Verify saved XAI evidence and publish aggregate-only tables and plots."""

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean

import numpy as np

from scripts.evaluate_visual_xai import CURVE_TARGETS, TARGETS, summarize
from visual_asset_intelligence.datasets.aadb import SCENE_LABELS, sha256_file
from visual_asset_intelligence.schemas.recommendation import RecommendationResponse
from visual_asset_intelligence.xai.evaluation import evaluate_ranking
from visual_asset_intelligence.xai.visual_evaluation import coefficient_stability
from visual_asset_intelligence.xai.visual_lime import local_weights, sample_masks

METRICS = (
    "heldout_weighted_r2",
    "heldout_weighted_mae",
    "original_absolute_error",
    "spearman_signed",
    "top_k_absolute_jaccard",
    "sign_agreement",
    "deletion_advantage",
    "insertion_advantage",
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def compare(actual, expected, label):
    """Compare recorded values without replacing undefined metrics by zero."""
    if isinstance(expected, dict):
        require(isinstance(actual, dict) and actual.keys() == expected.keys(), label)
        for key in expected:
            compare(actual[key], expected[key], f"{label}.{key}")
    elif isinstance(expected, (list, tuple)):
        require(isinstance(actual, (list, tuple)), label)
        require(len(actual) == len(expected), label)
        for i, (a, b) in enumerate(zip(actual, expected, strict=True)):
            compare(a, b, f"{label}[{i}]")
    elif isinstance(expected, float):
        require(
            type(actual) in (float, int)
            and math.isclose(actual, expected, abs_tol=1e-10, rel_tol=1e-7),
            f"{label}: {actual} != {expected}",
        )
    else:
        require(type(actual) is type(expected) and actual == expected, label)


def load_json(path):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            require(key not in result, f"Duplicate JSON key: {key}")
            result[key] = value
        return result

    return json.loads(path.read_text(encoding="utf-8-sig"), object_pairs_hook=unique)


def verify_ranking(path):
    report = load_json(path)
    require(
        report["schema_version"] == 1 and report["status"] == "passed",
        "Ranking report did not pass.",
    )
    names = {case["source"] for case in report["cases"]}
    require(
        names == {"standard_response.json", "personalized_response.json"}
        and len(report["cases"]) == 2,
        "Expected two original response captures.",
    )
    cases = []
    for case in report["cases"]:
        source = path.parent / case["source"]
        require(sha256_file(source) == case["source_sha256"], "Ranking source hash.")
        response = RecommendationResponse.model_validate_json(
            source.read_text(encoding="utf-8-sig"), strict=True
        )
        replay = evaluate_ranking(response)
        compare(case["summary"], replay["summary"], "Ranking replay summary")
        compare(
            case["evaluated_candidates"],
            replay["evaluated_candidates"],
            "Ranking candidate count",
        )
        compare(case["candidate_count"], replay["candidate_count"], "Candidate pool")
        sensitivity = [
            row["max_leave_one_out_delta_by_feature"]
            for row in replay["shap"]
            if row.get("max_leave_one_out_delta_by_feature") is not None
        ]
        features = sorted({key for row in sensitivity for key in row})
        cases.append(
            {
                "case": source.stem.removesuffix("_response"),
                "source_sha256": case["source_sha256"],
                "evaluated_candidates": replay["evaluated_candidates"],
                "candidate_count": replay["candidate_count"],
                "summary": replay["summary"],
                "elapsed_seconds": case["elapsed_seconds"],
                "reference_sensitivity_max": {
                    key: max(row[key] for row in sensitivity if key in row)
                    for key in features
                },
            }
        )
    return cases


def weighted_metrics(observed, estimated, weights):
    errors = observed - estimated
    center = np.average(observed, weights=weights)
    variance = float(np.sum(weights * (observed - center) ** 2))
    squared_error = float(np.sum(weights * errors**2))
    return {
        "weighted_mae": float(np.average(abs(errors), weights=weights)),
        "weighted_r2": 1.0 - squared_error / variance if variance > 1e-14 else None,
    }


def verify_curve(row, original, baseline, regions, steps):
    compare(sorted(row["region_order"]), list(range(regions)), "Curve permutation")
    points = row["points"]
    require(len(points) >= 2, "Too few curve points.")
    counts = [point["regions_changed"] for point in points]
    expected = sorted({round(i * regions / steps) for i in range(steps + 1)})
    compare(counts, expected, "Curve resolution and coverage")
    for point in points:
        compare(point["fraction"], point["regions_changed"] / regions, "Fraction")
        require(
            all(math.isfinite(point[key]) for key in ("deletion", "insertion")),
            "Non-finite curve score.",
        )
    for key, initial, final in (
        ("deletion", original, baseline),
        ("insertion", baseline, original),
    ):
        compare(points[0][key], initial, "Curve initial score")
        compare(points[-1][key], final, "Curve final score")
        auc = math.fsum(
            (b["fraction"] - a["fraction"]) * (a[key] + b[key]) / 2
            for a, b in zip(points[:-1], points[1:], strict=True)
        )
        compare(row[f"{key}_auc"], auc, "Curve AUC")


def verify_evidence(record, config, directory):
    filename = record["evidence_file"]
    require(
        filename == f"{record['asset_id']}.npz" and Path(filename).name == filename,
        "Unexpected evidence filename.",
    )
    path = directory / filename
    require(sha256_file(path) == record["evidence_sha256"], "Visual evidence hash.")
    with np.load(path, allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in archive.files}
    segments = arrays["segments"]
    regions = record["regions"]
    require(
        np.array_equal(np.unique(segments), np.arange(regions)),
        "Incorrect segmentation labels.",
    )
    compare(
        np.bincount(segments.ravel()).tolist(),
        record["region_pixel_counts"],
        "Segmentation coverage",
    )
    compare(arrays["targets"].tolist(), list(TARGETS), "Evidence targets")
    n, samples, outputs = len(config["seeds"]), config["samples"], len(TARGETS)
    for key, shape in {
        "masks": (n, samples, regions),
        "predictions": (n, samples, outputs),
        "weights": (n, samples),
        "coefficients": (n, regions, outputs),
        "intercepts": (n, outputs),
    }.items():
        require(
            arrays[key].shape == shape and np.isfinite(arrays[key]).all(),
            f"Invalid evidence array: {key}",
        )
    compare([row["seed"] for row in record["seeds"]], config["seeds"], "Seed list")
    for key in ("model_calls", "cached_calls"):
        compare(
            record[key],
            sum(row[f"fit_{key}"] + row[f"curve_{key}"] for row in record["seeds"]),
            "Inference accounting",
        )
    rng = np.random.default_rng(config["random_order_seed"])
    orders = [
        rng.permutation(regions).tolist() for _ in range(config["random_repeats"])
    ]
    for i, row in enumerate(record["seeds"]):
        masks = arrays["masks"][i]
        expected_masks, train = sample_masks(regions, samples, row["seed"])
        require(np.array_equal(masks, expected_masks), "Seed mask replay mismatch.")
        compare(row["train_samples"], train, "Training mask count")
        compare(row["heldout_samples"], samples - train, "Held-out mask count")
        weights = arrays["weights"][i]
        require(
            np.allclose(
                weights,
                local_weights(masks, config["kernel_width"]),
                atol=1e-12,
                rtol=1e-9,
            ),
            "Kernel weight mismatch.",
        )
        values = arrays["predictions"][i]
        coefficients = arrays["coefficients"][i]
        predictions = masks @ coefficients + arrays["intercepts"][i]
        compare(sorted(row["metrics"]), sorted(TARGETS), "Metric target list")
        compare(sorted(row["curves"]), sorted(CURVE_TARGETS), "Curve target list")
        for j, target in enumerate(TARGETS):
            metrics = row["metrics"][target]
            original, baseline = float(values[0, j]), float(values[1, j])
            compare(metrics["original_prediction"], original, "Original prediction")
            compare(metrics["all_off_prediction"], baseline, "Baseline prediction")
            compare(
                metrics["surrogate_original"],
                float(predictions[0, j]),
                "Original surrogate prediction",
            )
            compare(
                metrics["original_absolute_error"],
                abs(original - float(predictions[0, j])),
                "Original error",
            )
            splits = (("train", slice(0, train)), ("heldout", slice(train, None)))
            for key, part in splits:
                compare(
                    metrics[key],
                    weighted_metrics(
                        values[part, j], predictions[part, j], weights[part]
                    ),
                    f"{target}.{key}",
                )
            if target not in CURVE_TARGETS:
                continue
            curves = row["curves"][target]
            compare(
                curves["ranked"]["region_order"],
                np.argsort(-coefficients[:, j], kind="stable").tolist(),
                "Ranked curve order",
            )
            require(
                len(curves["random"]) == config["random_repeats"],
                "Random control count mismatch.",
            )
            compare(
                [item["region_order"] for item in curves["random"]],
                orders,
                "Random controls",
            )
            for item in [curves["ranked"], *curves["random"]]:
                verify_curve(item, original, baseline, regions, config["curve_steps"])
            for key, direction in (("deletion", 1), ("insertion", -1)):
                expected = mean(item[f"{key}_auc"] for item in curves["random"])
                compare(curves[f"random_mean_{key}_auc"], expected, "Random AUC")
                compare(
                    curves[f"{key}_advantage"],
                    direction * (expected - curves["ranked"][f"{key}_auc"]),
                    "Curve advantage",
                )
    pairs = []
    for i, first in enumerate(arrays["coefficients"]):
        for j in range(i + 1, n):
            pairs.append(
                {
                    "seeds": [config["seeds"][i], config["seeds"][j]],
                    "shared_masks": len(
                        {mask.tobytes() for mask in arrays["masks"][i]}
                        & {mask.tobytes() for mask in arrays["masks"][j]}
                    ),
                    "metrics": {
                        target: coefficient_stability(
                            first[:, k], arrays["coefficients"][j, :, k]
                        )
                        for k, target in enumerate(TARGETS)
                    },
                }
            )
    compare(record["stability"], pairs, "Stability replay")


def verify_visual(path, *, expected_scenes):
    report = load_json(path)
    require(
        report["schema_version"] == 1 and report["status"] == "completed",
        "Visual evaluation not completed.",
    )
    records = report["records"]
    scenes = [row["reference_scene_label"] for row in records]
    require(
        len(records) == expected_scenes
        and len(set(scenes)) == expected_scenes
        and set(scenes) <= set(SCENE_LABELS),
        "Incorrect reference scene coverage.",
    )
    require(
        len({row["asset_id"] for row in records}) == expected_scenes,
        "Duplicate evaluated assets.",
    )
    compare(
        report["selected"],
        [
            {key: row[key] for key in ("asset_id", "filename", "reference_scene_label")}
            for row in records
        ],
        "Recorded selection",
    )
    population = report["sampling_population"]
    compare(
        sorted(population["eligible_by_scene"]),
        sorted(SCENE_LABELS),
        "Population scene labels",
    )
    compare(
        sum(population["eligible_by_scene"].values()),
        population["eligible_labeled_images"],
        "Eligible count",
    )
    compare(
        population["eligible_labeled_images"]
        + population["excluded_missing_reference_scene"],
        population["manifest_images"],
        "Manifest count",
    )
    for row in records:
        require(row["status"] == "completed", "Failed image record.")
        verify_evidence(row, report["config"], path.parent)
    compare(report["summary"], summarize(records), "Visual aggregate replay")
    return report


def build_summary(ranking_path, visual_path, pilot_path=None):
    ranking = verify_ranking(ranking_path)
    full = verify_visual(visual_path, expected_scenes=len(SCENE_LABELS))
    pilot = None
    if pilot_path is not None:
        pilot = verify_visual(pilot_path, expected_scenes=3)
        for key in ("manifest_sha256", "sampling_population", "config"):
            compare(pilot[key], full[key], f"Pilot/full {key}")
        for key in (
            "model_name",
            "model_version",
            "scene_checkpoint_sha256",
            "image_size",
            "tta_views",
            "calibration",
        ):
            compare(pilot["runtime"][key], full["runtime"][key], f"Pilot/full {key}")
        compare(pilot["selected"], full["selected"][:3], "Pilot subset")
    stats = full["summary"]
    sources = {"ranking": sha256_file(ranking_path), "visual": sha256_file(visual_path)}
    if pilot_path is not None:
        sources["pilot"] = sha256_file(pilot_path)
    return {
        "schema_version": 1,
        "verification": "saved_evidence_replayed_no_model_inference",
        "source_report_sha256": sources,
        "ranking": ranking,
        "visual": {
            "manifest_sha256": full["manifest_sha256"],
            "population": full["sampling_population"],
            "config": full["config"],
            "runtime": full["runtime"],
            "summary": stats,
            "elapsed_seconds": full["elapsed_seconds"],
            "sampled_peak_process_rss_mib": full["sampled_peak_process_rss_mib"],
            "cache_hit_fraction": stats["cached_calls"]
            / (stats["model_calls"] + stats["cached_calls"]),
            "by_scene": [
                {
                    "scene": row["reference_scene_label"],
                    "metrics": summarize([row])["targets"],
                    "regions": row["regions"],
                    "model_calls": row["model_calls"],
                    "elapsed_seconds": row["elapsed_seconds"],
                }
                for row in full["records"]
            ],
        },
        "pilot": None
        if pilot is None
        else {
            "summary": pilot["summary"],
            "elapsed_seconds": pilot["elapsed_seconds"],
        },
    }


def format_number(value):
    return "N/A" if value is None else f"{value:.4f}"


def write_tables(summary, output):
    visual = summary["visual"]
    for filename, rows in (
        ("target_metrics.csv", [("all", visual["summary"]["targets"])]),
        (
            "scene_metrics.csv",
            [(row["scene"], row["metrics"]) for row in visual["by_scene"]],
        ),
    ):
        with (output / filename).open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(
                [
                    "scene",
                    "target",
                    "metric",
                    "mean",
                    "min",
                    "max",
                    "defined_count",
                    "total_count",
                ]
            )
            for scene, targets in rows:
                for target in TARGETS:
                    for metric, stat in targets[target].items():
                        writer.writerow(
                            [
                                scene,
                                target,
                                metric,
                                *(
                                    stat[key]
                                    for key in (
                                        "mean",
                                        "min",
                                        "max",
                                        "defined_count",
                                        "total_count",
                                    )
                                ),
                            ]
                        )


def write_markdown(summary, output):
    visual = summary["visual"]
    stats = visual["summary"]
    pop = visual["population"]
    config = visual["config"]
    lines = [
        "# Phase 4 — Explainable AI evaluation",
        "",
        "Aggregate results from saved, replayed numerical and visual evidence.",
        "No image data, asset identifiers, or individual recommendation results "
        "are published.",
        "",
        "## Protocol",
        "",
        f"- {pop['manifest_images']} manifest images; "
        f"{pop['eligible_labeled_images']} eligible; "
        f"{pop['excluded_missing_reference_scene']} lack reference scenes.",
        f"- {stats['completed_images']} completed images, one from each reference "
        "scene; fixed predicted scene during perturbations.",
        f"- Selection seed {config['selection_seed']}; seeds {config['seeds']}; "
        f"{config['samples']} masks per seed; SLIC and region-mean replacement.",
        "- Per-image seed averages, then equal-weight image means.",
        "- No new model execution was needed to produce this report.",
        "",
        "## Numerical ranking validation",
        "",
        "| Capture | Returned / candidate pool | Attribution residual | "
        "SHAP checked | SHAP residual | Order delta | CF replay | "
        "Found / unreachable / already | Seconds |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary["ranking"]:
        s = row["summary"]
        lines.append(
            f"| {row['case']} | {row['evaluated_candidates']}/{row['candidate_count']} "
            f"| {s['attribution_max_residual']:.2e} | {s['shap_targets_passed']} "
            f"| {s['shap_max_residual']} | {s['shap_max_order_delta']} "
            f"| {s['counterfactual_replay_passed']}/{s['counterfactual_goals']} "
            f"| {s['counterfactual_found']} / {s['counterfactual_unreachable']} / "
            f"{s['counterfactual_already_satisfied']} | {row['elapsed_seconds']:.3f} |"
        )
    lines += [
        "",
        "Unreachable goals are valid outcomes under the fixed one-feature policy.",
        "Leave-one-reference-out sensitivity is in the aggregate JSON; it measures "
        "a changed empirical baseline, not random-seed instability.",
        "",
        "## Visual fidelity and stability",
        "",
        "| Target | Weighted R² | Weighted MAE | Original error | Spearman | "
        "Top-k Jaccard | Sign agreement |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    metrics = stats["targets"]
    for target in TARGETS:
        values = [format_number(metrics[target][key]["mean"]) for key in METRICS[:6]]
        lines.append(f"| {target} | " + " | ".join(values) + " |")
    if summary["pilot"] is not None:
        lines += [
            "",
            "### Pilot versus full (overlapping samples)",
            "",
            "| Target | Pilot R² | Full R² | Pilot Spearman | Full Spearman | "
            "Pilot Jaccard | Full Jaccard |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for target in CURVE_TARGETS:
            pilot = summary["pilot"]["summary"]["targets"][target]
            values = [
                format_number(row[key]["mean"])
                for key in (
                    "heldout_weighted_r2",
                    "spearman_signed",
                    "top_k_absolute_jaccard",
                )
                for row in (pilot, metrics[target])
            ]
            lines.append(f"| {target} | " + " | ".join(values) + " |")
        lines += [
            "",
            "The three pilot images recur in the full benchmark. Differences "
            "describe expanded scene coverage, not an independent experiment.",
        ]
    lines += [
        "",
        "Undefined metrics stay undefined; ranges and defined counts are in the CSV.",
        "Weighted R² describes local held-out surrogate fidelity, not prediction "
        "accuracy against human aesthetic judgments. MAE has native target units.",
        "",
        "![Local fidelity](fidelity.png)",
        "",
        "![Stability across seeds](stability.png)",
        "",
        "![Fidelity by reference scene](scene_fidelity.png)",
        "",
        "## Perturbation curves",
        "",
        "| Target | Deletion advantage | Insertion advantage |",
        "|---|---:|---:|",
    ]
    for target in CURVE_TARGETS:
        d = metrics[target]["deletion_advantage"]["mean"]
        i = metrics[target]["insertion_advantage"]["mean"]
        lines.append(f"| {target} | {format_number(d)} | {format_number(i)} |")
    lines += [
        "",
        "Positive differences favor the signed LIME ordering over the mean "
        "of random orders; values have native target units.",
        "",
        "![Perturbation advantage](perturbation_advantage.png)",
        "",
        "## Computational cost",
        "",
        f"- Successful/failed images: {stats['completed_images']}/"
        f"{stats['failed_images']}.",
        f"- Model calls: {stats['model_calls']}; "
        f"cached calls: {stats['cached_calls']}; "
        f"cache-hit fraction: {visual['cache_hit_fraction']:.2%}.",
        f"- Mean model call: {stats['mean_model_call_ms']:.2f} ms; "
        f"wall time: {visual['elapsed_seconds']:.2f} s.",
        f"- Sampled process RSS maximum: {visual['sampled_peak_process_rss_mib']:.2f} "
        "MiB (not an instrumented exact peak).",
        f"- Runtime: {visual['runtime']['device']}, {config['threads']} threads; "
        f"PyTorch {visual['runtime']['torch']}.",
        "",
        "## Limitations",
        "",
        "- Ten stratified images are an engineering benchmark, not a population "
        "accuracy or reliability estimate. Reference labels can be classifier-derived.",
        "- The pilot is a subset of the full run and is not independent validation.",
        "- Two seeds and two random orders do not establish universal stability. "
        "Changing segmentation, replacement baseline or scene can change explanations.",
        "- Masked images may be out of distribution; neither fidelity nor perturbation "
        "advantages establish human agreement or causal pixel importance.",
        "- Numerical ranking checks apply to returned candidates only.",
        "- Replay verifies saved masks, kernel weights, scores, coefficients, "
        "stability, curve score arithmetic, and hashes; it does not rerun CNN/ViT "
        "inference or establish the authenticity of arbitrary modified source data.",
        "",
        "See the aggregate JSON for runtime, source digests, config and statistics.",
    ]
    (output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_plots(summary, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    visual = summary["visual"]
    targets = visual["summary"]["targets"]
    positions = np.arange(len(TARGETS))
    names = ["Overall score" if key == "overall_score" else key for key in TARGETS]
    colors = ("#147d80", "#3f79c7", "#955caf")

    def metric_values(metric):
        return [
            np.nan
            if targets[target][metric]["mean"] is None
            else targets[target][metric]["mean"]
            for target in TARGETS
        ]

    def finish(fig, filename):
        fig.tight_layout()
        fig.savefig(output / filename, dpi=160, bbox_inches="tight")
        plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 6), sharey=True)
    for ax, metric, title, color in zip(
        axes,
        METRICS[:2],
        ("Held-out weighted R²", "Held-out weighted MAE"),
        colors[:2],
        strict=True,
    ):
        vals = metric_values(metric)
        ax.barh(positions, vals, color=color)
        for i, val in enumerate(vals):
            if np.isfinite(val):
                ax.text(val, i, f" {val:.3f}", va="center", fontsize=8)
        ax.margins(x=0.16)
        ax.axvline(0, color="#536577", linewidth=0.7)
        ax.set_title(title)
        ax.set_yticks(positions, labels=names)
        ax.grid(axis="x", alpha=0.18)
    axes[0].invert_yaxis()
    fig.suptitle("Local surrogate fidelity — image-level means")
    finish(fig, "fidelity.png")

    fig, ax = plt.subplots(figsize=(10, 7))
    for j, (metric, title) in enumerate(
        zip(
            METRICS[3:6],
            ("Signed Spearman", "Top-k Jaccard", "Sign agreement"),
            strict=True,
        )
    ):
        ax.barh(
            positions + (j - 1) * 0.25,
            metric_values(metric),
            height=0.23,
            color=colors[j],
            label=title,
        )
    ax.set_yticks(positions, labels=names)
    ax.invert_yaxis()
    ax.axvline(0, color="#536577", linewidth=0.7)
    signed = [
        value for value in metric_values("spearman_signed") if math.isfinite(value)
    ]
    ax.set_xlim(min(0, min(signed, default=0) - 0.05), 1.02)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3, frameon=False)
    ax.set_xlabel("Mean stability metric (higher is better)")
    ax.grid(axis="x", alpha=0.18)
    finish(fig, "stability.png")

    rows = visual["by_scene"]
    matrix = np.asarray(
        [
            [
                row["metrics"][target]["heldout_weighted_r2"]["mean"]
                for target in TARGETS
            ]
            for row in rows
        ],
        dtype=float,
    )
    fig, ax = plt.subplots(figsize=(13, 6))
    masked = np.ma.masked_invalid(matrix)
    low = min(0, float(masked.min())) if masked.count() else 0
    im = ax.imshow(masked, cmap="viridis", vmin=low, vmax=1, aspect="auto")
    ax.set_xticks(np.arange(len(TARGETS)), labels=names, rotation=45, ha="right")
    ax.set_yticks(np.arange(len(rows)), labels=[row["scene"] for row in rows])
    for i, row in enumerate(matrix):
        for j, value in enumerate(row):
            if np.isfinite(value):
                color = "black" if (value - low) / (1 - low) > 0.7 else "white"
                ax.text(
                    j,
                    i,
                    f"{value:.2f}",
                    ha="center",
                    va="center",
                    color=color,
                    fontsize=8,
                )
            else:
                ax.text(j, i, "N/A", ha="center", va="center", fontsize=8)
    ax.set_title("Held-out weighted R² — one image per reference scene")
    fig.colorbar(im, ax=ax, label="Weighted R²")
    finish(fig, "scene_fidelity.png")

    fig, axes = plt.subplots(1, len(CURVE_TARGETS), figsize=(11, 4))
    for ax, target in zip(axes, CURVE_TARGETS, strict=True):
        values = [targets[target][key]["mean"] for key in METRICS[-2:]]
        ax.bar(("Deletion", "Insertion"), values, color=colors[:2])
        for i, value in enumerate(values):
            ax.text(
                i,
                value,
                f"{value:.4f}",
                ha="center",
                va="bottom" if value >= 0 else "top",
                fontsize=9,
            )
        ax.margins(y=0.22)
        ax.axhline(0, color="#536577", linewidth=0.7)
        ax.set_title(target if target != "overall_score" else "Overall score")
        ax.set_ylabel("Advantage (native units)")
    fig.suptitle("LIME vs random perturbation order — target-specific axes")
    finish(fig, "perturbation_advantage.png")


def run(ranking_path, visual_path, output, pilot_path=None):
    if output.exists():
        raise FileExistsError("Choose a new report output directory.")
    summary = build_summary(ranking_path, visual_path, pilot_path)
    output.mkdir(parents=True, exist_ok=False)
    write_tables(summary, output)
    write_markdown(summary, output)
    write_plots(summary, output)
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print("Ranking source hashes and numerical summaries replayed.")
    print("Visual artifact hashes, fidelity, stability and curve arithmetic verified.")
    print("Report:", output / "report.md")
    print("XAI REPORT GENERATION PASSED (NO MODEL INFERENCE)")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ranking-report", type=Path, required=True)
    parser.add_argument("--visual-report", type=Path, required=True)
    parser.add_argument("--pilot-report", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    run(args.ranking_report, args.visual_report, args.output_dir, args.pilot_report)


if __name__ == "__main__":
    main()
