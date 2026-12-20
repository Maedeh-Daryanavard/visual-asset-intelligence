"""Interactive numerical and visual explanations of recorded predictions."""

import streamlit as st

from frontend.api_client import ApiError
from frontend.ui import get_client, init_page
from frontend.xai_client import (
    configuration,
    matching_result,
    ranking_request,
    request_identity,
    run_ranking,
    run_visual,
    session_evidence,
    uploaded_evidence,
    visual_request,
)
from frontend.xai_navigation import (
    ASSET,
    FOCUS,
    LAST_RESPONSE,
    RANKING,
    SOURCE,
    UPLOAD_RESPONSE,
    VERSION,
    VISUAL,
    evidence_prefix,
    initialize_navigation,
)
from frontend.xai_views import (
    render_attribution,
    render_counterfactual,
    render_shap,
    render_visual,
    render_what_if,
)

init_page(
    "Explainable AI",
    "Inspect ranking decisions, reference assets and local visual evidence.",
    "🔎",
)
client = get_client()
try:
    config = configuration(client)
except ApiError as exc:
    st.error(str(exc))
    st.stop()

left, right = st.columns(2)
with left:
    with st.container(border=True):
        st.markdown("**Ranking intelligence**")
        st.caption("Available" if config.ranking_available else "Unavailable")
        st.caption("Attribution · SHAP · What-if · Counterfactual")
with right:
    with st.container(border=True):
        st.markdown("**Visual intelligence**")
        st.caption("Available" if config.visual_lime_available else "Unavailable")
        st.caption("Local image regions · fixed-scene LIME · fidelity")

try:
    handoff_workspace = initialize_navigation(st.session_state, client.base_url)
except ValueError as exc:
    st.warning(str(exc))
else:
    if handoff_workspace is not None:
        st.info(
            "Selection transferred. Review the inputs and explicitly run the analysis."
        )

workspace = st.radio(
    "Explanation workspace",
    [RANKING, VISUAL],
    horizontal=True,
    key="xai_workspace",
)


def execute(operation, payload, label, action, *, busy="Computing explanation…"):
    """Never start computation on rerun; never display results for changed requests."""
    identity = request_identity(client.base_url, operation, payload)
    state = st.session_state.setdefault("xai_results", {})
    if st.button(label, type="primary", key=f"xai_run_{operation}"):
        state.pop(operation, None)
        try:
            with st.spinner(busy):
                data = action()
            state[operation] = {"identity": identity, "data": data}
        except (ApiError, ValueError) as exc:
            st.error(str(exc))
    return matching_result(state, operation, identity)


def ranking_workspace():
    if not config.ranking_available:
        st.warning("Ranking explainability is not available on this backend.")
        return
    try:
        last = session_evidence(
            st.session_state.get("dashboard_recommendations"), client.base_url
        )
    except ValueError:
        last = None
    choices = [UPLOAD_RESPONSE]
    if last is not None:
        choices.insert(0, LAST_RESPONSE)
    if st.session_state.get(SOURCE) not in choices:
        st.session_state.pop(SOURCE, None)
    source = st.radio("Recommendation evidence", choices, horizontal=True, key=SOURCE)
    if source == UPLOAD_RESPONSE:
        upload = st.file_uploader(
            "Recorded recommendation JSON (max 2 MiB)", type=["json"]
        )
        if upload is None:
            st.info("Upload a complete response from the recommendation API.")
            return
        try:
            if upload.size > 2 * 1024 * 1024:
                raise ValueError("Recommendation JSON exceeds 2 MiB.")
            evidence = uploaded_evidence(upload.getvalue())
        except ValueError as exc:
            st.error(str(exc))
            return
    else:
        evidence = last
        st.caption("Last recorded response from this backend, not a new search.")
    rows = evidence["results"]
    if (
        evidence["count"] > config.max_candidates
        or evidence["candidate_count"] > config.max_candidates
    ):
        st.error("This response exceeds the connected backend's candidate limit.")
        return

    prefix = evidence_prefix(client.base_url, evidence)
    ranks = list(range(1, len(rows) + 1))
    st.markdown("### Recorded recommendation")
    cols = st.columns(3)
    cols[0].metric("Returned results", len(rows))
    cols[1].metric("Original candidates", evidence["candidate_count"])
    cols[2].metric("Unobserved candidates", evidence["candidate_count"] - len(rows))
    st.caption(
        "Recorded evidence is client supplied and numerically audited, not "
        "authenticated. All comparisons are limited to the returned candidates."
    )
    if evidence["query"]:
        st.text(f"Recorded query: {evidence['query']}")
    if evidence["target_scene"]:
        st.caption(f"Recorded target scene: {evidence['target_scene']}")
    with st.expander("Recorded asset IDs and model versions"):
        st.dataframe(
            [
                {
                    "Rank": row["rank"],
                    "Image": row["filename"],
                    "Score": row["recommendation_score"],
                    "Asset ID": row["asset_id"],
                    "Aesthetic model version": row["aesthetic_model_version"],
                }
                for row in rows
            ],
            hide_index=True,
            use_container_width=True,
        )
    labels = {
        "attribution": "Attribution",
        "shap": "Reference SHAP",
        "what_if": "What-if",
        "counterfactual": "Counterfactual",
    }
    options = [name for name in labels if name in config.operations]
    if not options:
        st.warning("No ranking operations configured.")
        return
    operation_key = f"{prefix}_operation"
    if st.session_state.get(operation_key) not in options:
        st.session_state.pop(operation_key, None)
    operation = st.radio(
        "Analysis",
        options,
        format_func=labels.__getitem__,
        horizontal=True,
        key=operation_key,
    )

    def rank_label(rank):
        return f"#{rank} · {rows[rank - 1]['filename']}"

    arguments = {}
    rank = 1
    if operation in ("attribution", "shap", "counterfactual"):
        key = f"{prefix}_target_rank"
        focus = st.session_state.get(FOCUS)
        if (
            key not in st.session_state
            and isinstance(focus, dict)
            and focus.get("prefix") == prefix
            and focus.get("rank") in ranks
        ):
            st.session_state[key] = focus["rank"]
        rank = st.selectbox("Target asset", ranks, format_func=rank_label, key=key)
        st.session_state[FOCUS] = {"prefix": prefix, "rank": rank}
    if operation == "attribution":
        others = [r for r in ranks if r != rank]
        if others:
            compare = st.selectbox(
                "Compare against",
                others,
                format_func=rank_label,
                key=f"{prefix}_compare_{rank}",
            )
            arguments = {"compare_ranks": [rank, compare]}
    elif operation == "shap":
        others = [r for r in ranks if r != rank]
        if not others:
            st.info("SHAP requires at least one other returned asset.")
            return
        limit = min(20, config.max_references, len(others))
        refs = st.multiselect(
            "Reference assets",
            others,
            default=others[:limit],
            format_func=rank_label,
            max_selections=limit,
            key=f"{prefix}_refs_{rank}",
        )
        st.caption(
            "References must have compatible effective weights and preference "
            "evidence; the backend rejects incompatible comparisons."
        )
        if not refs:
            st.info("Select at least one distinct reference.")
            return
        arguments = {"target_rank": rank, "reference_ranks": refs}
    elif operation == "what_if":
        st.markdown("**Hypothetical requested weights**")
        st.caption("These are relative weights, normalized by the ranking policy.")
        weights = {}
        for col, name in zip(
            st.columns(4),
            ("retrieval", "aesthetic", "context", "preference"),
            strict=True,
        ):
            weights[name] = col.slider(
                name.title(),
                0.0,
                1.0,
                float(evidence["requested_weights"][name]),
                0.01,
                key=f"{prefix}_weight_{name}",
                disabled=(
                    name == "preference" and not evidence["personalization_active"]
                ),
            )
        scenario = {"weights": weights}
        match = rows[0]["preference_match"]
        if match and evidence["personalization_active"]:
            with st.expander("Hypothetical captured preference targets"):
                targets = {}
                for item in match["matches"]:
                    if item["importance"] > 0:
                        name = item["attribute_name"]
                        targets[name] = st.slider(
                            name,
                            0.0,
                            1.0,
                            float(item["target"]),
                            0.01,
                            key=f"{prefix}_target_{name}",
                        )
                scenario["preference_targets"] = targets
        if sum(weights.values()) <= 0:
            st.warning("At least one weight must be positive.")
            return
        arguments = {"scenario": scenario}
    elif operation == "counterfactual":
        selected = rows[rank - 1]
        features = []
        if selected["components"]["aesthetic"] is not None:
            features.append("aesthetic")
        match = selected["preference_match"]
        if match:
            features.extend(
                item["attribute_name"]
                for item in match["matches"]
                if item["raw_score"] is not None and item["importance"] > 0
            )
        if not features:
            st.info("No captured normalized feature is available for this asset.")
            return
        feature = st.selectbox(
            "Feature to change", features, key=f"{prefix}_feature_{rank}"
        )
        desired = st.selectbox(
            "Desired rank (or better)", ranks, key=f"{prefix}_desired_{rank}"
        )
        arguments = {
            "goal": {
                "asset_rank": rank,
                "desired_rank": desired,
                "feature": feature,
            }
        }
        st.caption("Search uses the original settings, not the what-if scenario.")
    try:
        payload = ranking_request(operation, evidence, arguments)
    except ValueError as exc:
        st.error(str(exc))
        return
    envelope = execute(
        operation,
        payload,
        f"Run {labels[operation]}",
        lambda: run_ranking(client, operation, payload),
    )
    if envelope is not None:
        st.divider()
        result = envelope["result"]
        try:
            if operation == "attribution":
                render_attribution(result, rank)
            elif operation == "shap":
                render_shap(result)
            elif operation == "what_if":
                render_what_if(result)
            else:
                render_counterfactual(result)
            with st.expander("Explanation provenance"):
                st.text(envelope["evidence_sha256"])
                st.caption(f"{result['method']} · {result['scope']}")
                st.json(result["provenance"])
        except (KeyError, TypeError, ValueError, StopIteration):
            st.error("Backend returned incomplete explanation details.")


def visual_workspace():
    if not config.visual_lime_available or not config.visual_lime.available:
        st.warning("Visual LIME is unavailable. Enable the backend visual XAI service.")
        return
    limits = config.visual_lime
    st.markdown("### Explain a stored aesthetic prediction")
    st.caption(
        "Use a registered asset ID and, optionally, the pinned prediction model "
        "version. The backend verifies the scene, checkpoint and original scores."
    )
    asset_id = st.text_input(
        "Asset ID (64 lowercase hexadecimal characters)", max_chars=64, key=ASSET
    )
    version = st.text_input(
        "Prediction model version (optional)", max_chars=71, key=VERSION
    )
    cols = st.columns(2)
    segmentation = cols[0].selectbox("Segmentation", ["slic", "grid"])
    baseline = cols[1].selectbox("Perturbation baseline", ["region_mean", "gray"])
    cols = st.columns(3)
    regions = cols[0].slider(
        "Requested regions",
        limits.min_regions,
        limits.max_regions,
        min(max(24, limits.min_regions), limits.max_regions),
    )
    samples = cols[1].slider(
        "LIME samples",
        limits.min_samples,
        limits.max_samples,
        min(max(128, limits.min_samples), limits.max_samples),
    )
    seed = int(cols[2].number_input("Random seed", 0, 2**32 - 1, 42, step=1))
    st.info(
        "CPU analysis can take a minute or longer. One run explains all 12 outputs "
        "using shared model calls. Changing the displayed output does not rerun it."
    )
    if not asset_id.strip():
        st.caption("Enter the catalog asset ID to continue.")
        return
    try:
        payload = visual_request(
            asset_id=asset_id.strip(),
            model_version=version.strip() or None,
            segmentation=segmentation,
            regions=regions,
            samples=samples,
            seed=seed,
            baseline=baseline,
        )
    except ValueError as exc:
        st.error(str(exc))
        return
    result = execute(
        "visual",
        payload,
        "Generate visual explanation",
        lambda: run_visual(client, payload),
        busy="Running bounded CPU LIME inference. Please wait…",
    )
    if result is not None:
        st.divider()
        render_visual(result)


if workspace == RANKING:
    ranking_workspace()
else:
    visual_workspace()
