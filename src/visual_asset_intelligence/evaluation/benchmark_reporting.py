"""Generate aggregate, model-free reports from verified paired inference evidence."""

import csv
import hashlib
import json
import shutil
import tempfile
from pathlib import Path

from visual_asset_intelligence.datasets.aadb import ATTRIBUTES, SCENE_LABELS
from visual_asset_intelligence.evaluation.model_benchmark import (
    MAX_REPORT_BYTES,
    compare_runs,
)
from visual_asset_intelligence.mlops.evidence import canonical_digest

MODELS = ("teacher", "student")
COLORS = ("#46658b", "#07877f")
PLOT_NAMES = (
    "overall_quality.png",
    "attribute_correlations.png",
    "scene_performance.png",
    "cpu_performance.png",
    "deployment_footprint.png",
    "accuracy_efficiency.png",
    "prediction_scatter.png",
)
ARTIFACT_NAMES = (
    "comparison.json",
    "summary.md",
    "overall.csv",
    "attributes.csv",
    "scenes.csv",
    *PLOT_NAMES,
)
INDEX = "report_index.json"


def _unique_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate report key: {key}")
        result[key] = value
    return result


def read_json(path: Path) -> dict:
    with path.open("rb") as stream:
        raw = stream.read(MAX_REPORT_BYTES + 1)
    if len(raw) > MAX_REPORT_BYTES:
        raise ValueError("Report exceeds the maximum size.")
    data = json.loads(raw, object_pairs_hook=_unique_pairs)
    if not isinstance(data, dict):
        raise ValueError("Expected a JSON report object.")
    return data


def replay_comparison(comparison, teacher, student, dataset, samples):
    """Reject altered aggregates, even if a replacement hash was supplied."""
    replayed = compare_runs(teacher, student, dataset, samples)
    replayed["comparison_sha256"] = canonical_digest(replayed)
    if canonical_digest(comparison) != canonical_digest(replayed):
        raise ValueError(
            "Saved comparison differs from independently replayed metrics."
        )
    return replayed


def read_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, data):
    path.write_text(
        json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def fmt(value, digits=4):
    return "N/A" if value is None else f"{value:.{digits}f}"


def overall_rows(report):
    rows = []
    for model in MODELS:
        item = report[model]
        perf = item["performance"]
        rows.append(
            {
                "model": model,
                "model_name": item["model_name"],
                "model_version": item["model_version"],
                "pipeline_version": item["pipeline_version"],
                **item["quality"]["overall"],
                "mean_attribute_srcc": item["quality"]["mean_attribute_srcc"],
                "aesthetic_parameters": item["aesthetic_parameters"],
                "scene_parameters": item["scene_parameters"],
                "checkpoint_bytes": item["checkpoint_bytes"],
                "model_load_ms": item["model_load_ms"],
                "aesthetic_mean_ms": perf["aesthetic"]["mean_ms"],
                "pipeline_mean_ms": perf["pipeline"]["mean_ms"],
                "pipeline_median_ms": perf["pipeline"]["median_ms"],
                "pipeline_p95_ms": perf["pipeline"]["p95_ms"],
                "pipeline_p99_ms": perf["pipeline"]["p99_ms"],
                "pipeline_throughput_rps": perf["pipeline"]["throughput_rps"],
                "peak_measured_rss_mib": item["memory"]["peak_measured_rss_mib"],
                "failed_requests": perf["pipeline"]["failed_requests"],
            }
        )
    return rows


def attribute_rows(report):
    return [
        {
            "model": model,
            "attribute": name,
            **report[model]["quality"]["attributes"][name],
        }
        for name in ATTRIBUTES
        for model in MODELS
    ]


def scene_rows(report):
    rows = []
    for label in (*SCENE_LABELS, "unlabeled"):
        for model in MODELS:
            item = report[model]["per_reference_scene"][label]
            overall = item["overall"] or {}
            rows.append(
                {
                    "model": model,
                    "reference_scene": label,
                    "sample_count": item["count"],
                    **{
                        metric: overall.get(metric)
                        for metric in ("srcc", "plcc", "mae", "rmse", "bias")
                    },
                    "mean_attribute_srcc": item.get("mean_attribute_srcc"),
                    "valid_attribute_srcc_count": item.get(
                        "valid_attribute_srcc_count", 0
                    ),
                }
            )
    return rows


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def markdown_summary(report):
    teacher, student = overall_rows(report)
    delta = report["tradeoff"]
    lines = [
        "# Teacher–Student CPU Benchmark",
        "",
        f"- Protocol: {report['protocol']}",
        f"- Manifest: {report['manifest_sha256']}",
        f"- Comparison: {report['comparison_sha256']}",
        f"- Images: {report['sample_count']} / {report['manifest_count']}",
        f"- Full manifest: {report['full_manifest']}",
        f"- Scene annotation coverage: {report['scene_coverage']:.2%}",
        f"- CPU threads: {report['threads']}; warm-up: {report['warmup_count']}",
        "",
        "| Metric | Teacher | Student |",
        "|---|---:|---:|",
    ]
    for key, label, digits in (
        ("srcc", "Overall SRCC", 4),
        ("plcc", "Overall PLCC", 4),
        ("mae", "MAE", 4),
        ("rmse", "RMSE", 4),
        ("mean_attribute_srcc", "Mean attribute SRCC", 4),
        ("aesthetic_parameters", "Aesthetic parameters", 0),
        ("scene_parameters", "Shared classifier parameters", 0),
        ("checkpoint_bytes", "Aesthetic checkpoint bytes", 0),
        ("aesthetic_mean_ms", "Mean aesthetic latency (ms)", 2),
        ("pipeline_mean_ms", "Mean pipeline latency (ms)", 2),
        ("pipeline_p95_ms", "P95 pipeline latency (ms)", 2),
        ("pipeline_p99_ms", "P99 pipeline latency (ms)", 2),
        ("pipeline_throughput_rps", "Pipeline images/s", 2),
        ("peak_measured_rss_mib", "Sampled measured peak RSS (MiB)", 2),
    ):
        lines.append(
            f"| {label} | {fmt(teacher[key], digits)} | {fmt(student[key], digits)} |"
        )
    lines += [
        "",
        "## Trade-off",
        "",
        f"- Aesthetic latency speedup: {delta['aesthetic_mean_latency_speedup']:.2f}x.",
        f"- Pipeline latency speedup: {delta['pipeline_mean_latency_speedup']:.2f}x.",
        "- Aesthetic parameter reduction: "
        f"{delta['aesthetic_parameter_reduction_percent']:.2f}%.",
        "- Aesthetic checkpoint reduction: "
        f"{delta['aesthetic_checkpoint_reduction_percent']:.2f}%.",
        "- Sampled measured peak process RSS reduction: "
        f"{delta['sampled_measured_peak_rss_reduction_percent']:.2f}%.",
        f"- SRCC difference (student - teacher): "
        f"{fmt(delta['overall_student_minus_teacher']['srcc'])}.",
        "",
        "## Figures",
        "",
    ]
    for name in PLOT_NAMES:
        lines.append(f"![{name.replace('_', ' ').removesuffix('.png')}]({name})")
        lines.append("")
    lines += [
        "## Interpretation boundary",
        "",
        "Both models use the same verified images and predicted scene classifier.",
        "Reference scene groups describe annotations, not predicted categories.",
        "Undefined correlations are omitted, not replaced with zero.",
        "The benchmark uses a single measured CPU pass after warm-up; it is",
        "not a repeated-run significance test, API benchmark, GPU benchmark,",
        "energy measurement, or neuromorphic hardware evaluation.",
        "RSS is sampled process memory, not model-only allocator memory.",
        "Only aggregate tables and unlabelled prediction scatter plots are exported.",
        "",
    ]
    return "\n".join(lines)


def _bars(ax, labels, teacher, student, *, horizontal=False, correlation=False):
    """Draw defined metrics only; missing values are explicitly annotated."""
    for offset, values, color, name in zip(
        (-0.19, 0.19), (teacher, student), COLORS, ("Teacher", "Student"), strict=True
    ):
        positions = [i + offset for i in range(len(labels))]
        defined = [(pos, val) for pos, val in zip(positions, values) if val is not None]
        if defined:
            x, y = zip(*defined, strict=True)
            if horizontal:
                ax.barh(x, y, height=0.36, color=color, label=name)
            else:
                ax.bar(x, y, width=0.36, color=color, label=name)
        for pos, value in zip(positions, values, strict=True):
            if value is None:
                if horizontal:
                    ax.text(0.01, pos, "N/A", va="center", fontsize=8)
                else:
                    ax.text(pos, 0.01, "N/A", ha="center", fontsize=8)
    if horizontal:
        ax.set_yticks(range(len(labels)), labels)
        ax.invert_yaxis()
        ax.grid(axis="x", alpha=0.18)
    else:
        ax.set_xticks(range(len(labels)), labels)
        ax.grid(axis="y", alpha=0.18)
    if correlation:
        all_values = [v for v in [*teacher, *student] if v is not None]
        lower = min(0, min(all_values, default=0) - 0.04)
        if horizontal:
            ax.set_xlim(max(-1, lower), 1)
        else:
            ax.set_ylim(max(-1, lower), 1)
    ax.set_axisbelow(True)
    if ax.get_legend_handles_labels()[0]:
        ax.legend(loc="best", frameon=False)


def generate_plots(directory, report, teacher, student, dataset):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t, s = overall_rows(report)
    rows = (t, s)

    def vals(keys):
        return [[row[k] for k in keys] for row in rows]

    def save(fig, name, title):
        fig.suptitle(title, fontweight="bold", fontsize=15)
        fig.savefig(directory / name, dpi=165, bbox_inches="tight")
        plt.close(fig)

    with plt.rc_context(
        {
            "font.family": "DejaVu Sans",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titleweight": "bold",
            "figure.facecolor": "white",
        }
    ):
        fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
        _bars(
            axes[0],
            ["SRCC", "PLCC", "Mean attr.\nSRCC"],
            *vals(["srcc", "plcc", "mean_attribute_srcc"]),
            correlation=True,
        )
        axes[0].set_title("Correlation (higher is better)")
        _bars(axes[1], ["MAE", "RMSE"], *vals(["mae", "rmse"]))
        axes[1].set_title("Error (lower is better)")
        save(fig, PLOT_NAMES[0], "Overall aesthetic prediction quality")

        fig, axes = plt.subplots(
            1, 2, figsize=(12, 6), sharey=True, layout="constrained"
        )
        for ax, metric in zip(axes, ("srcc", "plcc"), strict=True):
            data = [
                [report[m]["quality"]["attributes"][a][metric] for a in ATTRIBUTES]
                for m in MODELS
            ]
            _bars(ax, list(ATTRIBUTES), *data, horizontal=True, correlation=True)
            ax.set_title(metric.upper())
        # Both subplots have a shared categorical y axis; set direction once.
        axes[0].set_ylim(len(ATTRIBUTES) - 0.5, -0.5)
        save(fig, PLOT_NAMES[1], "Aesthetic attribute correlations")

        groups = list(report["teacher"]["per_reference_scene"])
        labels = [
            f"{g} (n={report['teacher']['per_reference_scene'][g]['count']})"
            for g in groups
        ]
        data = [
            [
                (report[m]["per_reference_scene"][g]["overall"] or {}).get("srcc")
                for g in groups
            ]
            for m in MODELS
        ]
        fig, ax = plt.subplots(figsize=(8, 6), layout="constrained")
        _bars(ax, labels, *data, horizontal=True, correlation=True)
        ax.set_xlabel("Overall SRCC")
        save(fig, PLOT_NAMES[2], "Performance by reference scene")

        fig, axes = plt.subplots(
            1,
            2,
            figsize=(12, 4.5),
            layout="constrained",
            gridspec_kw={"width_ratios": [2, 1]},
        )
        _bars(
            axes[0],
            ["Aesthetic\nmean", "Pipeline\nmean", "Pipeline\nP95", "Pipeline\nP99"],
            *vals(
                [
                    "aesthetic_mean_ms",
                    "pipeline_mean_ms",
                    "pipeline_p95_ms",
                    "pipeline_p99_ms",
                ]
            ),
        )
        axes[0].set_ylabel("Milliseconds")
        _bars(axes[1], ["Pipeline"], *vals(["pipeline_throughput_rps"]))
        axes[1].set_ylabel("Images / second")
        save(fig, PLOT_NAMES[3], "CPU latency and throughput")

        fig, axes = plt.subplots(1, 3, figsize=(12, 4), layout="constrained")
        for ax, key, label, divisor in zip(
            axes,
            ("aesthetic_parameters", "checkpoint_bytes", "peak_measured_rss_mib"),
            (
                "Aesthetic parameters (M)",
                "Aesthetic checkpoint (MiB)",
                "Peak RSS (MiB)",
            ),
            (1e6, 1024**2, 1),
            strict=True,
        ):
            ax.bar(
                ["Teacher", "Student"], [r[key] / divisor for r in rows], color=COLORS
            )
            ax.set_title(label)
            ax.grid(axis="y", alpha=0.18)
            ax.set_axisbelow(True)
        save(fig, PLOT_NAMES[4], "Deployment footprint")

        fig, ax = plt.subplots(figsize=(7, 4.8), layout="constrained")
        for row, color in zip(rows, COLORS, strict=True):
            if row["srcc"] is not None:
                ax.scatter(
                    row["pipeline_mean_ms"],
                    row["srcc"],
                    color=color,
                    s=90,
                    label=row["model"].title(),
                )
        ax.set_xlabel("Mean pipeline latency (ms; lower is better)")
        ax.set_ylabel("Overall SRCC (higher is better)")
        ax.set_xlim(left=0)
        ax.set_ylim(-1 if any((r["srcc"] or 0) < 0 for r in rows) else 0, 1)
        if ax.collections:
            ax.legend(frameon=False)
        ax.grid(alpha=0.18)
        save(fig, PLOT_NAMES[5], "Accuracy–efficiency trade-off")

        ref = [dataset.records[row.asset_id].overall_score for row in teacher.records]
        teacher_values = [row.overall_score for row in teacher.records]
        student_values = [row.overall_score for row in student.records]
        low, high = (
            min([0, *ref, *teacher_values, *student_values]),
            max([1, *ref, *teacher_values, *student_values]),
        )
        fig, axes = plt.subplots(1, 3, figsize=(13, 4.6), layout="constrained")
        for ax, x, y, xl, yl, color in zip(
            axes,
            (ref, ref, teacher_values),
            (teacher_values, student_values, student_values),
            ("Ground truth", "Ground truth", "Teacher"),
            ("Teacher", "Student", "Student"),
            (*COLORS, "#744d9c"),
            strict=True,
        ):
            ax.scatter(x, y, s=10, alpha=0.35, color=color, linewidths=0)
            ax.plot([low, high], [low, high], linestyle="--", color="#6b7280")
            ax.set(xlabel=xl, ylabel=yl, xlim=(low, high), ylim=(low, high))
            ax.set_aspect("equal", adjustable="box")
        save(fig, PLOT_NAMES[6], "Paired prediction agreement (native scores)")


def verify_report_directory(directory, report):
    if directory.is_symlink() or (directory / INDEX).is_symlink():
        raise ValueError("Report directory or index is a symbolic link.")
    index = read_json(directory / INDEX)
    if (
        index.get("schema_version") != 1
        or index.get("comparison_sha256") != report["comparison_sha256"]
        or set(index.get("files", {})) != set(ARTIFACT_NAMES)
        or set(index)
        != {"schema_version", "comparison_sha256", "files", "index_sha256"}
        or index["index_sha256"]
        != canonical_digest({k: v for k, v in index.items() if k != "index_sha256"})
    ):
        raise ValueError("Invalid report index.")
    if {p.name for p in directory.iterdir()} != {*ARTIFACT_NAMES, INDEX}:
        raise ValueError("Unexpected report directory contents.")
    for name, digest in index["files"].items():
        path = directory / name
        if path.is_symlink() or not path.is_file() or read_hash(path) != digest:
            raise ValueError(f"Report artifact fingerprint mismatch: {name}")
    if canonical_digest(read_json(directory / "comparison.json")) != canonical_digest(
        report
    ):
        raise ValueError("Report comparison mismatch.")
    return index


def generate_report(directory, report, teacher, student, dataset):
    """Write all artifacts to a new directory; never replace an existing report."""
    if directory.exists():
        raise FileExistsError(f"Report directory already exists: {directory}")
    directory.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=".benchmark-report-", dir=directory.parent))
    try:
        write_json(stage / "comparison.json", report)
        write_csv(stage / "overall.csv", overall_rows(report))
        write_csv(stage / "attributes.csv", attribute_rows(report))
        write_csv(stage / "scenes.csv", scene_rows(report))
        (stage / "summary.md").write_text(markdown_summary(report), encoding="utf-8")
        generate_plots(stage, report, teacher, student, dataset)
        index = {
            "schema_version": 1,
            "comparison_sha256": report["comparison_sha256"],
            "files": {name: read_hash(stage / name) for name in ARTIFACT_NAMES},
        }
        index["index_sha256"] = canonical_digest(index)
        write_json(stage / INDEX, index)
        verify_report_directory(stage, report)
        stage.rename(directory)
    finally:
        if stage.exists():
            shutil.rmtree(stage)
    return index
