"""Generate aggregate Markdown, JSON and plots from the four saved evaluations."""

import argparse
import json
from pathlib import Path

from visual_asset_intelligence.evaluation.reporting import (
    build_public_summary,
    read_reports,
)

LABELS = {
    "M1": "Visual",
    "M2": "CLIP text",
    "M3": "Hybrid",
    "M4": "+ Aesthetic",
    "M5": "+ Context",
    "M6": "+ Preference",
}


def write_markdown(summary, path):
    overall = summary["overall_prediction"]
    scene = summary["scene_classification"]
    lines = [
        "# Recommendation evaluation results",
        "",
        "Generated from the verified evaluation reports. No raw image data, "
        "asset IDs or individual query results are included.",
        "",
        "## Protocol",
        "",
        f"- {summary['asset_count']} content-safe AADB test images; "
        f"{summary['scene_reference_count']} CADB-matched scene references.",
        "- 80 queries (30 visual, 20 text, 30 hybrid).",
        "- Main method comparison: 30 shared hybrid queries, three per scene.",
        "- Six synthetic preference profiles; candidate pool 50; RRF k=60.",
        "- Cutoffs: 1, 5, 10 and 20.",
        "- Scene relevance is a proxy, not human retrieval judgments.",
        "",
        "## Prediction validation",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| Overall SRCC | {overall['srcc']:.4f} |",
        f"| Overall PLCC | {overall['plcc']:.4f} |",
        f"| Overall MAE | {overall['mae']:.4f} |",
        f"| Overall RMSE | {overall['rmse']:.4f} |",
        f"| Mean attribute SRCC | {summary['mean_attribute_srcc']:.4f} |",
        f"| Scene accuracy | {scene['accuracy']:.2%} |",
        f"| Scene balanced accuracy | {scene['balanced_accuracy']:.2%} |",
        f"| Scene macro-F1 | {scene['macro_f1']:.4f} |",
        "",
        "![Attribute-level prediction SRCC](attribute_prediction.png)",
        "",
        "## Main quality results (paired hybrid queries, top 5)",
        "",
        "| Method | NDCG | Precision | Recall | Mean aesthetic |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in summary["paired_quality"]:
        if row["k"] == 5:
            method = row["method"]
            lines.append(
                f"| {method} – {LABELS[method]} | {row['ndcg']:.4f} | "
                f"{row['precision']:.4f} | {row['recall']:.4f} | "
                f"{row['mean_aesthetic']:.4f} |"
            )
    lines += [
        "",
        "M6 is the equal-weight average of the six synthetic profiles.",
        "",
        "![Ranking quality](ranking_quality.png)",
        "",
        "![NDCG sensitivity to cutoff](cutoff_sensitivity.png)",
        "",
        "## Paired effects at top 5",
        "",
        "Differences are method minus control; the 95% scene-cluster bootstrap "
        "intervals are exploratory (10 clusters; no multiplicity correction).",
        "",
        "| Contrast | Profile | Metric | Delta | 95% interval | "
        "Without other queries |",
        "|---|---|---|---:|---|---:|",
    ]
    for row in summary["paired_effects_at_5"]:
        if row["profile"] and (
            row["control"] != "M6-no-preference" or row["metric"] != "preference_match"
        ):
            continue
        lo, hi = row["ci95"]
        lines.append(
            f"| {row['method']} vs {row['control']} | {row['profile'] or '—'} | "
            f"{row['metric']} | {row['delta']:+.4f} | [{lo:+.4f}, {hi:+.4f}] | "
            f"{row['without_other']:+.4f} |"
        )
    lines += [
        "",
        "![Preference effects](preference_effects.png)",
        "",
        "## Warm computational benchmark",
        "",
        "Ten queries, five repeats per method, 300 requests total. "
        "M6 latency uses only color-high; all results match the stored rankings.",
        "",
        "| Method | Mean (ms) | P50 (ms) | P95 (ms) | Serial requests/s | Matches |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in summary["benchmark_summary"]:
        lines.append(
            f"| {row['method']} | {row['mean_ms']:.2f} | {row['median_ms']:.2f} | "
            f"{row['p95_ms']:.2f} | {row['throughput_rps']:.2f} | "
            f"{row['ranking_matches']}/{row['requests']} |"
        )
    lines += [
        "",
        "![Warm latency](warm_latency.png)",
        "",
        "## Limitations",
        "",
        *(f"- {item}" for item in summary["limitations"]),
        "",
        "The machine-readable aggregate results and source checksums are in "
        "[summary.json](summary.json).",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_plots(summary, directory):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.titleweight": "bold",
        }
    )
    colors = ["#475569", "#b45309", "#94a3b8", "#2878a0", "#087f5b", "#7c3aed"]

    def save(fig, name):
        fig.tight_layout()
        fig.savefig(directory / name, dpi=180, bbox_inches="tight")
        plt.close(fig)

    at5 = [row for row in summary["paired_quality"] if row["k"] == 5]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for ax, metric, title in zip(
        axes,
        ("ndcg", "precision", "mean_aesthetic"),
        ("NDCG@5", "Precision@5", "Mean aesthetic@5"),
        strict=True,
    ):
        bars = ax.bar(
            [row["method"] for row in at5],
            [row[metric] for row in at5],
            color=colors,
        )
        ax.bar_label(bars, fmt="%.3f", fontsize=8, padding=2)
        ax.set_ylim(0, 1)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.15)
    fig.suptitle("Quality on 30 shared hybrid queries (M6 = six-profile mean)")
    save(fig, "ranking_quality.png")

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for method, color in zip(LABELS, colors, strict=True):
        rows = [row for row in summary["paired_quality"] if row["method"] == method]
        ax.plot(
            [row["k"] for row in rows],
            [row["ndcg"] for row in rows],
            marker="o",
            label=f"{method} {LABELS[method]}",
            color=color,
            linestyle=("--" if method in {"M1", "M2"} else "-"),
        )
    ax.set_xticks(summary["cutoffs"])
    ax.set_ylim(0, 1)
    ax.set_xlabel("Cutoff K")
    ax.set_ylabel("NDCG")
    ax.set_title("Ranking sensitivity across cutoffs")
    ax.legend(fontsize=8, ncol=2)
    ax.grid(alpha=0.15)
    save(fig, "cutoff_sensitivity.png")

    effects = [
        row
        for row in summary["paired_effects_at_5"]
        if row["method"] == "M6"
        and row["control"] == "M6-no-preference"
        and row["metric"] == "preference_match"
    ]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for i, row in enumerate(effects):
        delta = row["delta"]
        lo, hi = row["ci95"]
        ax.plot([lo, hi], [i, i], color="#64748b", linewidth=2)
        ax.scatter(delta, i, color="#087f5b", zorder=3)
    ax.axvline(0, color="#475569", linestyle="--", linewidth=1)
    ax.set_yticks(range(len(effects)), [row["profile"] for row in effects])
    ax.invert_yaxis()
    ax.set_xlabel("Preference match difference vs. no preference")
    ax.set_title("Personalization effects (exploratory 95% cluster intervals)")
    ax.grid(axis="x", alpha=0.15)
    save(fig, "preference_effects.png")

    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    latency = summary["benchmark_summary"]
    x = list(range(len(latency)))
    first = ax.bar(
        [i - 0.18 for i in x],
        [row["mean_ms"] for row in latency],
        width=0.36,
        label="Mean",
        color="#2878a0",
    )
    second = ax.bar(
        [i + 0.18 for i in x],
        [row["p95_ms"] for row in latency],
        width=0.36,
        label="P95",
        color="#94a3b8",
    )
    ax.bar_label(first, fmt="%.1f", fontsize=8, padding=2)
    ax.bar_label(second, fmt="%.1f", fontsize=8, padding=2)
    ax.set_ylim(0, max(row["p95_ms"] for row in latency) * 1.18)
    ax.set_xticks(x, [row["method"] for row in latency])
    ax.set_ylabel("Latency (ms)")
    ax.set_title("Warm serial in-process benchmark (M6: color-high)")
    ax.legend()
    ax.grid(axis="y", alpha=0.15)
    save(fig, "warm_latency.png")

    fig, ax = plt.subplots(figsize=(8, 4.8))
    attributes = sorted(
        (
            (name, value["srcc"])
            for name, value in summary["attribute_prediction"].items()
            if value["srcc"] is not None
        ),
        key=lambda item: item[1],
    )
    if not attributes:
        raise ValueError("No valid attribute SRCC results")
    bars = ax.barh(
        [name for name, _ in attributes],
        [value for _, value in attributes],
        color="#2878a0",
    )
    ax.bar_label(bars, fmt="%.3f", fontsize=8, padding=3)
    ax.set_xlim(min(0, min(value for _, value in attributes) - 0.08), 1)
    ax.set_xlabel("Spearman correlation (SRCC)")
    ax.set_title("Attribute prediction on the 872-image evaluation subset")
    ax.grid(axis="x", alpha=0.15)
    save(fig, "attribute_prediction.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    reports, digests = read_reports(args.metrics_dir)
    summary = build_public_summary(reports, digests)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    write_markdown(summary, args.output_dir / "results.md")
    write_plots(summary, args.output_dir)
    print("Source reports and provenance verified")
    print("Aggregate JSON and Markdown written")
    print("Five evaluation plots generated")
    print("Output:", args.output_dir)
    print("FINAL EVALUATION REPORT COMPLETED")


if __name__ == "__main__":
    main()
