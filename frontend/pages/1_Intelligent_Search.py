"""Visual, semantic and hybrid image retrieval."""

from time import perf_counter

import streamlit as st
from pydantic import ValidationError

from frontend.api_client import ApiError
from frontend.search_payloads import (
    MODES,
    build_search_spec,
    prepare_image,
    query_signature,
)
from frontend.ui import (
    FORMATS,
    ORIENTATIONS,
    get_client,
    init_page,
    number,
    selected_filters,
    show_thumbnail,
)

init_page(
    "Intelligent Search",
    "Find visual assets by reference image, semantic description, or both.",
    "🔍",
)
client = get_client()
mode = st.selectbox("Search method", MODES, key="search_mode")
hybrid = mode in MODES[3:]
uploaded = mode in (MODES[0], MODES[4])
indexed = mode in (MODES[1], MODES[3])
text_search = mode in (MODES[2], MODES[3], MODES[4])

asset_id = ""
query = ""
file = None
candidate_k = 20
visual_weight = 0.5
threshold = None
filters = None

with st.form("search_options"):
    left, right = st.columns([2, 1])
    with left:
        if uploaded:
            file = st.file_uploader(
                "Reference image",
                type=["jpg", "jpeg", "png", "webp", "bmp"],
                help="Up to 25 MiB and 25 million pixels.",
                key=f"search_upload_{mode}",
            )
        if indexed:
            asset_id = st.text_input(
                "Indexed asset ID",
                key="search_asset_id_indexed",
                max_chars=64,
                help="Choose an asset in Asset Explorer or paste its ID.",
            )
        if text_search:
            query = st.text_area(
                "Text query",
                placeholder="A mountain landscape at sunset",
                max_chars=1000,
                key="search_query",
            )
    with right:
        top_k = st.slider("Number of results", 1, 20, 5)
        if hybrid:
            candidate_k = st.slider("Candidates per modality", 20, 100, 40)
            visual_weight = st.slider("Visual weight", 0.0, 1.0, 0.5, 0.05)
            st.caption("Semantic weight is the remaining weight.")
        else:
            use_threshold = st.checkbox("Minimum similarity threshold")
            minimum = st.slider("Cosine similarity", -1.0, 1.0, 0.5, 0.05)
            if use_threshold:
                threshold = minimum
    if hybrid:
        left, right = st.columns(2)
        image_format = left.selectbox("Image format", FORMATS)
        orientation = right.selectbox("Orientation", ORIENTATIONS)
        filters = selected_filters(image_format, orientation)
    submitted = st.form_submit_button("Search assets", type="primary")

if submitted:
    st.session_state.pop("dashboard_search_result", None)

spec = None
signature = None
content = None
try:
    spec = build_search_spec(
        mode,
        asset_id=asset_id,
        query=query,
        top_k=top_k,
        candidate_k=candidate_k,
        threshold=threshold,
        visual_weight=visual_weight,
        filters=filters,
    )
    if uploaded:
        if file is None:
            raise ValueError("Select a reference image.")
        content = file.getvalue()
        preview = prepare_image(file.name, content)
        st.image(preview, caption="Query image", width=300)
    signature = query_signature(spec, content)
except ValidationError as exc:
    if submitted:
        st.error("; ".join(error["msg"] for error in exc.errors()[:4]))
except ValueError as exc:
    if submitted:
        st.error(str(exc))

if submitted and signature is not None:
    try:
        with st.spinner("Searching the image library..."):
            started = perf_counter()
            if spec.upload:
                data = client.upload(
                    spec.path, file.name, content, file.type, data=spec.payload
                )
            else:
                data = client.post(spec.path, spec.payload)
            elapsed = perf_counter() - started
        st.session_state["dashboard_search_result"] = {
            "signature": signature,
            "backend": client.base_url,
            "data": data,
            "elapsed": elapsed,
        }
    except ApiError as exc:
        st.error(str(exc))

saved = st.session_state.get("dashboard_search_result")
if saved and saved["signature"] == signature and saved["backend"] == client.base_url:
    data = saved["data"]
    st.divider()
    st.subheader("Search results")
    c1, c2, c3 = st.columns(3)
    c1.metric("Retrieved assets", data["count"])
    c2.metric("Response time", number(saved["elapsed"] * 1000, " ms", 1))
    c3.metric("Backend latency", number(data.get("total_latency_ms"), " ms", 1))

    if hybrid:
        with st.expander("Retrieval diagnostics"):
            st.write(
                {
                    key.replace("_", " "): data[key]
                    for key in (
                        "visual_candidates",
                        "semantic_candidates",
                        "unique_candidates",
                        "eligible_assets",
                    )
                    if key in data
                }
            )

    results = data["results"]
    if not results:
        st.info("No matching images found.")
    for start in range(0, len(results), 3):
        columns = st.columns(3)
        for rank, (column, result) in enumerate(
            zip(columns, results[start : start + 3], strict=False),
            start=start + 1,
        ):
            with column, st.container(border=True):
                show_thumbnail(client, result["asset_id"], gallery_key=f"search_{rank}")
                st.text(f"{rank}. {result['filename']}")
                score_key = "fusion_score" if hybrid else "score"
                label = "RRF fusion score" if hybrid else "Cosine similarity"
                st.metric(label, number(result.get(score_key), precision=4))
                with st.expander("Ranking details"):
                    st.json(result)
elif saved and not submitted:
    st.info("Search settings changed. Submit the search to refresh results.")
