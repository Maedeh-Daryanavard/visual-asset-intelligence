"""Explore the published evaluation; no model inference or database writes."""

import streamlit as st

from frontend.charts import INDIGO, TEAL, confusion_chart
from frontend.evaluation_data import (
    METHOD_LABELS,
    load_evaluation_summary,
    rows_at_cutoff,
)
from frontend.ui import init_page, number

init_page(
    "Evaluation Analytics",
    "Published, reproducible benchmark results — independent of the live library.",
    "📊",
)
try:
    report = load_evaluation_summary()
except (OSError, ValueError):
    st.warning(
        "The published evaluation summary is missing or invalid. "
        "Restore docs/evaluation/summary.json from the repository."
    )
    st.stop()

c1, c2, c3, c4 = st.columns(4)
c1.metric("Evaluation images", report.asset_count)
c2.metric("Scene references", report.scene_reference_count)
c3.metric("Benchmark queries", sum(report.query_counts.values()))
c4.metric("Warm requests", report.benchmark_requests)

st.caption(
    f"{report.dataset} · {report.query_counts.get('hybrid', 0)} paired hybrid queries"
    f" · Candidate pool {report.candidate_k} · RRF k={report.rrf_k}"
)

prediction, ranking, preferences, performance = st.tabs(
    ("Model quality", "Ranking quality", "Preference effects", "Efficiency")
)
with prediction:
    overall = report.overall_prediction
    cols = st.columns(4)
    for col, metric in zip(cols, ("srcc", "plcc", "mae", "rmse"), strict=True):
        col.metric(metric.upper(), number(getattr(overall, metric), precision=4))
    st.subheader("Attribute prediction")
    attribute_rows = [
        {"Attribute": name, "SRCC": metrics.srcc, "MAE": metrics.mae}
        for name, metrics in report.attribute_prediction.items()
    ]
    st.metric("Mean attribute SRCC", number(report.mean_attribute_srcc, precision=4))
    st.bar_chart(attribute_rows, x="Attribute", y="SRCC", horizontal=True, color=TEAL)
    st.dataframe(attribute_rows, hide_index=True)

    st.subheader("Scene classification")
    scene = report.scene_classification
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Accuracy", number(scene.accuracy * 100, "%", 2))
    c2.metric("Balanced accuracy", number(scene.balanced_accuracy * 100, "%", 2))
    c3.metric("Macro F1", number(scene.macro_f1, precision=4))
    c4.metric("Weighted F1", number(scene.weighted_f1, precision=4))
    st.altair_chart(
        confusion_chart(scene.labels, scene.confusion_matrix),
        use_container_width=True,
    )
    with st.expander("Confusion matrix — rows are reference scenes"):
        st.dataframe(
            [
                {
                    "Reference scene": label,
                    **dict(zip(scene.labels, row, strict=True)),
                }
                for label, row in zip(scene.labels, scene.confusion_matrix, strict=True)
            ],
            hide_index=True,
        )

with ranking:
    k = st.selectbox(
        "Evaluation cutoff K",
        report.cutoffs,
        index=report.cutoffs.index(5) if 5 in report.cutoffs else 0,
    )
    metric = st.selectbox(
        "Ranking metric",
        ("ndcg", "precision", "recall", "mean_aesthetic", "scene_match"),
    )
    rows = rows_at_cutoff(report, k)
    st.bar_chart(rows, x="method", y=metric, color=TEAL)
    st.dataframe(
        [{**row, "Description": METHOD_LABELS[row["method"]]} for row in rows],
        hide_index=True,
    )
    st.caption(
        "All six methods use the same paired hybrid queries. "
        "M6 averages six synthetic profiles; category-level relevance is a proxy."
    )
    st.subheader("Cutoff sensitivity")
    st.line_chart(
        [row.model_dump() for row in report.paired_quality],
        x="k",
        y=metric,
        color="method",
    )

with preferences:
    st.subheader("Personalized recommendation at K=5")
    rows = [row.model_dump() for row in report.personalized_quality_at_5]
    st.bar_chart(rows, x="profile", y=["control_preference_match", "preference_match"])
    st.dataframe(rows, hide_index=True)
    st.caption(
        "Preference match is evaluated against reference annotations, "
        "not measured user satisfaction."
    )
    st.subheader("Paired robustness contrasts")
    effects = [
        {
            "Method": row.method,
            "Control": row.control,
            "Profile": row.profile or "—",
            "Metric": row.metric,
            "Delta": row.delta,
            "CI lower": row.ci95[0],
            "CI upper": row.ci95[1],
            "Without other": row.without_other,
        }
        for row in report.paired_effects_at_5
    ]
    st.dataframe(effects, hide_index=True)
    st.caption(
        f"Exploratory 95% scene-cluster intervals · "
        f"{report.bootstrap_resamples:,} resamples · no multiplicity correction."
    )

with performance:
    timings = [row.model_dump() for row in report.benchmark_summary]
    st.bar_chart(timings, x="method", y=["mean_ms", "p95_ms"], color=[TEAL, INDIGO])
    st.dataframe(timings, hide_index=True)
    st.caption(
        f"Warm serial in-process benchmark · {report.benchmark_threads} threads · "
        f"M6 uses {report.benchmark_profile}. Not HTTP or concurrent throughput."
    )
    st.metric(
        "Ranking consistency",
        f"{sum(row.ranking_matches for row in report.benchmark_summary)}"
        f"/{report.benchmark_requests}",
    )

with st.expander("Protocol, provenance and limitations", expanded=True):
    st.text(report.aesthetic_model)
    st.code(report.aesthetic_model_version)
    for limitation in report.limitations:
        st.write(f"• {limitation}")
    st.caption("Source: docs/evaluation/summary.json. No recomputation on page load.")
