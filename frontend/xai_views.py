"""Presentation of backend-supplied numerical and visual explanations."""

import altair as alt
import streamlit as st

from frontend.charts import INDIGO, TEAL
from frontend.ui import number
from frontend.xai_client import TARGETS, preview_bytes


def signed_chart(rows, name_key, value_key, title):
    values = [
        {"feature": str(row[name_key]), "value": row[value_key]}
        for row in rows
        if row[value_key] is not None
    ]
    if not values:
        return
    chart = (
        alt.Chart(alt.Data(values=values))
        .mark_bar(cornerRadiusEnd=3, size=17)
        .encode(
            x=alt.X("value:Q", title=title, scale=alt.Scale(zero=True)),
            y=alt.Y("feature:N", title=None, sort=None),
            color=alt.condition(
                alt.datum.value < 0, alt.value(INDIGO), alt.value(TEAL)
            ),
            tooltip=["feature:N", alt.Tooltip("value:Q", format=".5f")],
        )
        .properties(height=max(150, len(values) * 28))
    )
    st.altair_chart(chart, use_container_width=True)


def metrics(items):
    for col, (label, value, precision) in zip(
        st.columns(len(items)), items, strict=True
    ):
        col.metric(label, number(value, precision=precision))


def render_attribution(result, rank):
    asset = next(row for row in result["assets"] if row["rank"] == rank)
    st.subheader(f"Rank {rank} · recorded score")
    metrics(
        [
            ("Final score", asset["score"], 5),
            ("Reconstructed", asset["reconstructed_score"], 5),
            ("Absolute residual (max)", result["max_absolute_score_residual"], 9),
        ]
    )
    st.caption("Actual weighted contributions after missing-data handling.")
    signed_chart(asset["criteria"], "name", "contribution", "Score contribution")
    st.dataframe(
        [
            {
                "Criterion": row["name"],
                "Component": row["score"],
                "Requested weight": row["requested_weight"],
                "Effective weight": row["effective_weight"],
                "Contribution": row["contribution"],
                "Available": row["available"],
            }
            for row in asset["criteria"]
        ],
        hide_index=True,
        use_container_width=True,
    )
    if asset["missing_components"]:
        st.warning("Missing components: " + ", ".join(asset["missing_components"]))
    if asset["decision_reason"]:
        st.caption(asset["decision_reason"])
    if asset["attributes"]:
        st.markdown("**Preference contribution breakdown**")
        st.caption(
            "These terms decompose the preference contribution, not extra score."
        )
        signed_chart(
            asset["attributes"],
            "attribute_name",
            "ranking_contribution",
            "Contribution to final score",
        )
        st.dataframe(asset["attributes"], hide_index=True, use_container_width=True)
    pair = result["comparison"]
    if pair:
        st.divider()
        st.subheader(
            f"Why rank {pair['first_rank']} versus rank {pair['second_rank']}?"
        )
        st.metric("Score difference (first − second)", f"{pair['score_delta']:+.5f}")
        st.caption("Ordering basis: " + pair["ordering_basis"].replace("_", " "))
        signed_chart(pair["criterion_deltas"], "criterion", "delta", "Score difference")
        if pair["attribute_deltas"]:
            with st.expander("Preference difference"):
                signed_chart(
                    pair["attribute_deltas"],
                    "attribute_name",
                    "delta",
                    "Preference score difference",
                )


def render_shap(result):
    st.subheader("Reference-based SHAP")
    metrics(
        [
            ("Reference baseline", result["baseline_score"], 5),
            ("Target score", result["target"]["score"], 5),
            ("Score difference", result["score_delta"], 5),
            ("Residual", result["residual"], 9),
        ]
    )
    st.caption(
        "Exact empirical interventional SHAP relative to the selected returned "
        "references, at fixed compatible effective weights."
    )
    signed_chart(result["criteria"], "feature", "shap_value", "SHAP value")
    st.dataframe(result["criteria"], hide_index=True, use_container_width=True)
    preference = result["preference"]
    if preference:
        st.markdown("**Nested preference SHAP**")
        st.caption("Decomposition of the preference SHAP term, not additional score.")
        signed_chart(
            preference["attributes"], "feature", "shap_value", "Preference SHAP value"
        )
        st.dataframe(
            preference["attributes"], hide_index=True, use_container_width=True
        )
    with st.expander("Reference assets"):
        st.dataframe(result["references"], hide_index=True, use_container_width=True)


def render_what_if(result):
    st.subheader("Simulated ranking")
    metrics(
        [
            ("Replayed candidates", result["simulated_candidate_count"], 0),
            ("Unobserved candidates", result["unobserved_candidate_count"], 0),
            ("Excluded in simulation", result["excluded_count"], 0),
        ]
    )
    st.caption("Only recorded returned assets were replayed. No retrieval or writes.")
    rows = result["results"]
    included = [row for row in rows if not row["excluded"]]
    if included:
        values = [
            {"asset": f"Original #{row['original_rank']}", "stage": stage, "score": val}
            for row in included
            for stage, val in (
                ("Recorded", row["original_score"]),
                ("Simulated", row["score"]),
            )
        ]
        chart = (
            alt.Chart(alt.Data(values=values))
            .mark_bar(cornerRadiusEnd=3)
            .encode(
                x=alt.X(
                    "score:Q", title="Recommendation score", scale=alt.Scale(zero=True)
                ),
                y=alt.Y("asset:N", title=None, sort=None),
                yOffset="stage:N",
                color=alt.Color(
                    "stage:N",
                    scale=alt.Scale(
                        domain=["Recorded", "Simulated"], range=[INDIGO, TEAL]
                    ),
                    title=None,
                ),
                tooltip=["asset:N", "stage:N", alt.Tooltip("score:Q", format=".5f")],
            )
            .properties(height=max(200, 36 * len(included)))
        )
        st.altair_chart(chart, use_container_width=True)
    st.dataframe(
        [
            {
                "Image": row["filename"],
                "Original rank": row["original_rank"],
                "Simulated rank": row["rank"],
                "Original score": row["original_score"],
                "Simulated score": row["score"],
                "Score change": row["score_delta"],
                "Excluded": row["excluded"],
            }
            for row in rows
        ],
        hide_index=True,
        use_container_width=True,
    )


def render_counterfactual(result):
    st.subheader("Conditional counterfactual")
    status = result["status"]
    if status == "found":
        st.success("A sufficient one-feature change was found on the bounded grid.")
    elif status == "already_satisfied":
        st.info("The recorded rank already meets the goal.")
    elif status == "unreachable":
        st.warning("The goal is unreachable by changing this feature alone.")
    else:
        st.error("Unexpected counterfactual status.")
        return
    metrics(
        [
            ("Original rank", result["initial_rank"], 0),
            ("Best endpoint rank", result["endpoint_rank"], 0),
            ("Original feature", result["initial_feature_value"], 4),
            ("Required feature", result["hypothetical_feature_value"], 4),
        ]
    )
    chosen = result["counterfactual"]
    if chosen:
        metrics(
            [
                ("Hypothetical rank", chosen["rank"], 0),
                ("Hypothetical score", chosen["score"], 5),
                ("Normalized change", result["normalized_change"], 4),
            ]
        )
    if result["previous_grid_point"]:
        prior = result["previous_grid_point"]
        st.caption(
            f"Previous grid value {prior['value']:.4f}: rank {prior['rank']}. "
            f"Grid step: {result['grid_step']:.3f}."
        )
    st.info(
        "This is a numerical scenario under the original ranking settings; "
        "it is not a pixel edit, a causal explanation, or a full-catalog guarantee."
    )


def render_visual(result):
    st.subheader("Local visual evidence")
    st.text(result["filename"])
    metrics(
        [
            ("Model calls", result["model_calls"], 0),
            ("Actual regions", result["actual_regions"], 0),
            ("Elapsed (s)", result["elapsed_seconds"], 1),
        ]
    )
    st.caption(f"Fixed scene: {result['scene_label']} · {result['method']}")
    target = st.selectbox("Prediction to explain", TARGETS, key="xai_visual_target")
    data = result["targets"][target]
    w, h = result["preview_width"], result["preview_height"]
    images = (
        ("Original", result["original_png_base64"]),
        ("Segmentation", result["boundaries_png_base64"]),
        (target.replace("_", " "), data["overlay_png_base64"]),
    )
    for col, (label, value) in zip(st.columns(3), images, strict=True):
        with col:
            st.markdown(f"**{label}**")
            st.image(preview_bytes(value, w, h), use_container_width=True)
    st.caption("Green = positive coefficient; red = negative. Scale is per output.")
    m = data["metrics"]
    metrics(
        [
            ("Original prediction", m["original_prediction"], 5),
            ("Held-out weighted R²", m["heldout"]["weighted_r2"], 3),
            ("Held-out weighted MAE", m["heldout"]["weighted_mae"], 5),
            ("Original surrogate error", m["original_absolute_error"], 5),
        ]
    )
    st.caption(
        "R² is the local surrogate's fit on held-out perturbations, not IAQA "
        "accuracy; it may be negative or undefined (—)."
    )
    values = [
        {"region": str(i), "coefficient": value}
        for i, value in enumerate(data["coefficients"])
    ]
    signed_chart(values, "region", "coefficient", "Local signed regional coefficient")
    with st.expander("All prediction outputs"):
        st.dataframe(
            [
                {
                    "Output": name,
                    "Original": entry["metrics"]["original_prediction"],
                    "Held-out R²": entry["metrics"]["heldout"]["weighted_r2"],
                    "Held-out MAE": entry["metrics"]["heldout"]["weighted_mae"],
                    "Parity error": entry["parity"]["absolute_error"],
                }
                for name, entry in result["targets"].items()
            ],
            hide_index=True,
            use_container_width=True,
        )
    with st.expander("Model and perturbation provenance"):
        st.text(result["asset_id"])
        st.text(result["model_version"])
        st.json(
            {
                key: result[key]
                for key in (
                    "prediction_id",
                    "model_name",
                    "scene_index",
                    "fit_count",
                    "heldout_count",
                    "source_width",
                    "source_height",
                    "request",
                    "kernel_width",
                    "ridge_alpha",
                )
            }
        )
    st.caption(
        "LIME is a local perturbation approximation with fixed scene context. "
        "Regional coefficients are not human aesthetic judgments."
    )
