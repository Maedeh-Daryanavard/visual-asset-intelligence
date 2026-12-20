"""Inspect stored predictions and analyze new images without registering them."""

from hashlib import sha256
from time import perf_counter

import streamlit as st

from frontend.api_client import ApiError
from frontend.charts import attribute_chart
from frontend.recommendation_payloads import validate_asset_id
from frontend.search_payloads import prepare_image
from frontend.ui import (
    get_client,
    init_page,
    number,
    open_xai_selection,
    show_thumbnail,
)
from frontend.xai_navigation import aesthetic_visual_handoff

init_page(
    "Aesthetic Intelligence",
    "Scene-aware aesthetic quality and eleven attribute predictions.",
    "🎨",
)
client = get_client()

try:
    info = client.get("/aesthetics/model-info")
    status = (
        "Ready for inference"
        if info["enabled"] and info["checkpoints_available"]
        else "Inference unavailable"
    )
    with st.sidebar:
        st.subheader("Model")
        st.write(info["model_name"])
        st.caption(f"{info['backbone']} · {info['device']} · {status}")
except ApiError as exc:
    st.sidebar.warning(str(exc))

try:
    stats = client.get("/aesthetics/stats")
    c1, c2, c3 = st.columns(3)
    c1.metric("Registered assets", number(stats.get("total_assets")))
    c2.metric("Analyzed assets", number(stats.get("predicted_assets")))
    c3.metric("Coverage", number(stats.get("coverage_percent"), "%", 1))
except ApiError as exc:
    st.warning(str(exc))

pending = st.session_state.pop("pending_aesthetic_asset", None)
if pending:
    st.session_state["aesthetic_mode"] = "Stored prediction"
    st.session_state["aesthetic_asset"] = pending

input_panel, result_panel = st.columns([1, 1.65], gap="large")
with input_panel, st.container(border=True):
    st.subheader("Image source")
    mode = st.radio(
        "Analysis source",
        ("Stored prediction", "Upload image"),
        horizontal=True,
        key="aesthetic_mode",
    )
    identity = None
    content = None
    file = None
    asset_id = None
    preview = None

    if mode == "Stored prediction":
        raw_id = st.text_input("Asset ID", max_chars=64, key="aesthetic_asset")
        st.caption("Choose an asset in Asset Explorer or paste its ID.")
        if raw_id:
            try:
                asset_id = validate_asset_id(raw_id)
                identity = ("stored", asset_id, client.base_url)
                show_thumbnail(client, asset_id)
            except ValueError as exc:
                st.warning(str(exc))
        st.caption("Reads the latest stored result without modifying the dataset.")
    else:
        file = st.file_uploader(
            "Upload an image", type=["jpg", "jpeg", "png", "webp", "bmp"]
        )
        if file is not None:
            content = file.getvalue()
            try:
                preview = prepare_image(file.name, content)
                identity = ("upload", sha256(content).hexdigest(), client.base_url)
                st.image(preview, caption=file.name, width=350)
            except ValueError as exc:
                st.warning(str(exc))
        st.caption("Uploaded images are analyzed without registering them.")

    label = "Load prediction" if mode == "Stored prediction" else "Analyze image"
    if st.button(label, type="primary", disabled=identity is None):
        st.session_state.pop("dashboard_aesthetic_result", None)
        try:
            started = perf_counter()
            with st.spinner("Loading aesthetic prediction..."):
                if mode == "Stored prediction":
                    prediction = client.get(f"/aesthetics/results/{asset_id}")
                else:
                    prediction = client.upload(
                        "/aesthetics/predict", file.name, content, file.type
                    )
            st.session_state["dashboard_aesthetic_result"] = {
                "identity": identity,
                "prediction": prediction,
                "elapsed": perf_counter() - started,
            }
        except ApiError as exc:
            st.error(str(exc))

with result_panel, st.container(border=True):
    st.subheader("Aesthetic prediction")
    saved = st.session_state.get("dashboard_aesthetic_result")
    if saved and saved["identity"] == identity:
        result = saved["prediction"]
        cols = st.columns(2)
        cols[0].metric(
            "Overall aesthetic score", number(result["overall_score"], precision=4)
        )
        cols[1].metric("Predicted scene", result["scene"]["label"].title())
        confidence = result["scene"].get("confidence")
        cols = st.columns(2)
        cols[0].metric(
            "Scene confidence",
            number(confidence * 100 if confidence is not None else None, "%", 1),
        )
        cols[1].metric(
            "Model inference time", number(result["inference_time_ms"], " ms", 1)
        )
        st.caption(f"API round-trip: {saved['elapsed'] * 1000:.1f} ms")
        if mode == "Stored prediction":
            try:
                selection = aesthetic_visual_handoff(saved, client.base_url, asset_id)
            except ValueError:
                selection = None
            if selection is not None and st.button(
                "Explain image (LIME)", key="aesthetic_xai_visual"
            ):
                open_xai_selection(selection)
        st.subheader("Attribute analysis")
        st.altair_chart(attribute_chart(result["attributes"]), use_container_width=True)
        with st.expander("Attribute values"):
            st.dataframe(result["attributes"], hide_index=True)
        st.caption(
            "Repetition and Symmetry: [0, 1]. Other attributes: [-1, 1]. "
            "The predictions reflect learned judgments rather than objective beauty."
        )
        with st.expander("Model provenance"):
            st.text(result["model_name"])
            st.code(result["model_version"])
            st.caption(result["predicted_at"])
            st.json(result)
    else:
        st.info("Select an indexed asset or upload an image to view predictions.")
