"""Context-aware personalized recommendation and ranking explanations."""

from time import perf_counter

import streamlit as st

from frontend.api_client import ApiError
from frontend.charts import TEAL
from frontend.preference_widgets import preference_inputs
from frontend.recommendation_payloads import (
    build_profile_payload,
    build_recommendation_payload,
    request_identity,
)
from frontend.ui import (
    FORMATS,
    ORIENTATIONS,
    get_client,
    init_page,
    number,
    open_xai_selection,
    selected_filters,
    show_thumbnail,
    use_asset_for_aesthetics,
)
from frontend.xai_navigation import (
    ranking_handoff,
    recommendation_visual_handoff,
)

init_page(
    "Explainable Recommendations",
    "Combine retrieval relevance, aesthetic quality, context and user preferences.",
    "✨",
)
client = get_client()

try:
    config = client.get("/recommendation/config")
    stats = client.get("/recommendation/stats")
except ApiError as exc:
    st.error(str(exc))
    st.stop()

models = stats["available_aesthetic_models"]
if not models:
    st.warning("No stored aesthetic model versions are available.")
    st.stop()

labels = {
    "text": "Text query",
    "indexed_image": "Indexed image",
    "hybrid": "Indexed image + text",
}
pending = st.session_state.pop("pending_recommendation_asset", None)
if pending:
    st.session_state["rec_mode"] = "indexed_image"
    st.session_state["rec_asset"] = pending

mode = st.selectbox(
    "Query type",
    config["supported_query_modes"],
    format_func=labels.get,
    key="rec_mode",
)
left, right = st.columns([2, 1])
with left:
    asset_id = (
        st.text_input("Asset ID", max_chars=64, key="rec_asset")
        if mode in ("indexed_image", "hybrid")
        else ""
    )
    query = (
        st.text_area("Text query", max_chars=1000, key="rec_query")
        if mode in ("text", "hybrid")
        else ""
    )
    target_scene = st.selectbox("Target scene", [None, *config["supported_scenes"]])
with right:
    model_index = st.selectbox(
        "Prediction model",
        range(len(models)),
        format_func=lambda i: (
            f"{models[i]['model_name']} · {models[i]['coverage_percent']:.1f}%"
            f" · {models[i]['model_version'][:16]}"
        ),
    )
    model = models[model_index]
    st.caption(f"Stored predictions: {model['predicted_assets']:,}")
    maximum = min(20, config["max_top_k"], config["max_retrieval_top_k"])
    top_k = st.slider("Recommendations", 1, maximum, min(5, maximum))

st.subheader("Personalization")
source = st.radio(
    "Preference source",
    ("None", "Stored profile", "Inline preferences"),
    horizontal=True,
)
inline = None
profile_id = None
profile_updated_at = None
preferences = []
profile_ready = True
if source == "Stored profile":
    try:
        page = client.get("/profiles", limit=100, offset=0)
        profiles = {row["profile_id"]: row for row in page["profiles"]}
    except ApiError as exc:
        st.error(str(exc))
        profiles = {}
    if profiles:
        profile_id = st.selectbox(
            "Profile",
            list(profiles),
            format_func=lambda value: f"{profiles[value]['name']} · {value[:8]}",
        )
        selected = profiles[profile_id]
        profile_updated_at = selected.get("updated_at")
        st.dataframe(selected["preferences"], hide_index=True)
        if page["total"] > len(profiles):
            st.caption("Showing the first 100 profiles.")
    else:
        st.info("Create a profile first or use inline preferences.")
        st.page_link("pages/4_Preference_Profiles.py", label="Manage profiles")
        profile_ready = False
elif source == "Inline preferences":
    preferences = preference_inputs("rec_inline")

with st.expander("Ranking and retrieval settings", expanded=True):
    defaults = config[
        "default_personalized_weights" if source != "None" else "default_weights"
    ]
    cols = st.columns(4)
    weights = {}
    for col, key in zip(
        cols, ("retrieval", "aesthetic", "context", "preference"), strict=True
    ):
        active = (key != "context" or target_scene is not None) and (
            key != "preference" or source != "None"
        )
        weights[key] = (
            col.slider(
                key.title(),
                0.0,
                1.0,
                float(defaults[key]) if active else 0.0,
                0.05,
                disabled=not active,
                key=f"rec_weight_{key}_{source}_{active}",
            )
            if active
            else 0.0
        )
        if not active:
            col.caption(f"{key.title()} inactive")
    st.caption("Relative weights are normalized by the ranking engine.")
    left, right = st.columns(2)
    with left:
        max_candidates = config["max_candidate_k"]
        candidate_k = st.slider(
            "Candidates per modality",
            top_k,
            max_candidates,
            max(top_k, min(50, max_candidates)),
        )
        pool_max = min(candidate_k, config["max_retrieval_top_k"])
        if pool_max > top_k:
            retrieval_top_k = st.slider(
                "Fused reranking pool",
                top_k,
                pool_max,
                max(top_k, min(config["recommended_retrieval_top_k"], pool_max)),
            )
        else:
            retrieval_top_k = top_k
            st.caption(f"Fused reranking pool: {top_k}")
        visual_weight = (
            st.slider("Visual fusion weight", 0.0, 1.0, 0.5, 0.05)
            if mode == "hybrid"
            else 0.5
        )
    with right:
        context_mode = st.selectbox(
            "Context matching", config["supported_context_modes"]
        )
        missing_policy = st.selectbox(
            "Missing aesthetic prediction",
            config["supported_missing_prediction_policies"],
        )
        preference_policy = st.selectbox(
            "Missing preference attribute",
            config["supported_preference_missing_policies"],
        )
    left, right = st.columns(2)
    filters = selected_filters(
        left.selectbox("Image format", FORMATS),
        right.selectbox("Orientation", ORIENTATIONS),
    )

payload = None
identity = None
error = None
try:
    if source == "Inline preferences":
        inline = build_profile_payload("Inline dashboard preferences", preferences)
    if not profile_ready:
        raise ValueError("Select an available preference profile.")
    payload = build_recommendation_payload(
        mode=mode,
        asset_id=asset_id,
        query=query,
        top_k=top_k,
        retrieval_top_k=retrieval_top_k,
        candidate_k=candidate_k,
        visual_weight=visual_weight,
        rrf_k=config["default_rrf_k"],
        filters=filters,
        model_name=model["model_name"],
        model_version=model["model_version"],
        weights=weights,
        target_scene=target_scene,
        context_mode=context_mode,
        missing_policy=missing_policy,
        profile=inline,
        profile_id=profile_id,
        preference_missing_policy=preference_policy,
    )
    identity = request_identity(payload, profile_updated_at)
except ValueError as exc:
    error = str(exc)

if st.button("Generate recommendations", type="primary"):
    st.session_state.pop("dashboard_recommendations", None)
    if error:
        st.error(error)
    else:
        try:
            started = perf_counter()
            with st.spinner("Retrieving and reranking candidates..."):
                data = client.post("/recommendation/recommend", payload)
            st.session_state["dashboard_recommendations"] = {
                "data": data,
                "signature": identity,
                "backend": client.base_url,
                "elapsed": perf_counter() - started,
            }
        except ApiError as exc:
            st.error(str(exc))

saved = st.session_state.get("dashboard_recommendations")
if saved and saved["signature"] == identity and saved["backend"] == client.base_url:
    data = saved["data"]
    st.divider()
    st.subheader("Recommended assets")
    cols = st.columns(4)
    cols[0].metric("Results", data["count"])
    cols[1].metric("Candidate pool", data["candidate_count"])
    cols[2].metric("With predictions", data["candidates_with_predictions"])
    cols[3].metric("Response time", number(saved["elapsed"] * 1000, " ms", 1))
    st.caption(
        f"Personalization: {'active' if data['personalization_active'] else 'off'}"
        f" · Excluded candidates: {data['excluded_candidates']}"
    )
    if not data["results"]:
        st.info("No assets meet the current ranking constraints.")
    for result in data["results"]:
        with st.container(border=True):
            image, details = st.columns([1, 3])
            with image:
                show_thumbnail(
                    client, result["asset_id"], gallery_key=f"rec_{result['rank']}"
                )
                if st.button(
                    "Aesthetic details", key=f"rec_asset_detail_{result['asset_id']}"
                ):
                    use_asset_for_aesthetics(result["asset_id"])
                if st.button(
                    "Explain ranking", key=f"rec_xai_rank_{result['asset_id']}"
                ):
                    try:
                        selection = ranking_handoff(
                            saved, client.base_url, result["rank"]
                        )
                    except ValueError as exc:
                        st.warning(str(exc))
                    else:
                        open_xai_selection(selection)
                try:
                    visual_selection = recommendation_visual_handoff(
                        result, client.base_url
                    )
                except ValueError:
                    visual_selection = None
                if visual_selection is not None and st.button(
                    "Explain image (LIME)", key=f"rec_xai_visual_{result['asset_id']}"
                ):
                    open_xai_selection(visual_selection)
            with details:
                st.text(f"{result['rank']}. {result['filename']}")
                c1, c2, c3 = st.columns(3)
                c1.metric(
                    "Recommendation score",
                    number(result["recommendation_score"], precision=4),
                )
                c2.metric(
                    "Aesthetic score",
                    number(result["overall_aesthetic_score"], precision=4),
                )
                c3.metric("Scene", result["scene_label"] or "—")
                st.caption(
                    f"Retrieval rank: {result['retrieval_rank']} → "
                    f"Recommendation rank: {result['rank']}"
                )
                contributions = [
                    {"criterion": key, "contribution": value}
                    for key, value in result["contributions"].items()
                ]
                st.bar_chart(
                    contributions,
                    x="criterion",
                    y="contribution",
                    horizontal=True,
                    color=TEAL,
                )
                with st.expander("Why this result?"):
                    for reason in result["explanation"]:
                        st.write(reason)
                    st.write("Normalized scores", result["components"])
                    st.write("Effective weights", result["effective_weights"])
                    match = result["preference_match"]
                    if match is not None:
                        st.metric(
                            "Preference match",
                            number(match["score"], precision=4),
                        )
                        st.caption(
                            f"Matched attributes: {match['matched_attributes']}/"
                            f"{match['active_attributes']} · "
                            f"Coverage: {match['coverage']:.1%}"
                        )
                        st.dataframe(match["matches"], hide_index=True)
                    st.code(result["asset_id"])
    with st.expander("Request and diagnostics"):
        st.json(payload)
        st.write({key: value for key, value in data.items() if key != "results"})
elif saved:
    st.info("Query or settings changed. Generate recommendations to refresh.")
