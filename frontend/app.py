"""Interactive dashboard for visual asset retrieval."""

import os
import time
from io import BytesIO

import requests
import streamlit as st
from PIL import Image, UnidentifiedImageError

API_URL = os.getenv(
    "VAI_API_URL",
    "http://127.0.0.1:8000",
).rstrip("/")

st.set_page_config(
    page_title="Visual Asset Intelligence",
    page_icon="🔍",
    layout="wide",
)

st.title("Visual Asset Intelligence")

st.caption("AI-powered visual similarity search using DINOv2 and Qdrant.")

with st.sidebar:
    st.header("Search Settings")

    top_k = st.slider(
        "Number of results",
        min_value=1,
        max_value=20,
        value=5,
    )

    use_threshold = st.checkbox("Enable similarity threshold")

    threshold = st.slider(
        "Minimum cosine similarity",
        min_value=-1.0,
        max_value=1.0,
        value=0.5,
        step=0.05,
        disabled=not use_threshold,
    )

    st.divider()

    st.subheader("System Status")

    try:
        response = requests.get(
            f"{API_URL}/retrieval/stats",
            timeout=5,
        )

        response.raise_for_status()

        stats = response.json()

        st.success("Backend connected")

        st.metric(
            "Indexed assets",
            stats["indexed_assets"],
        )

        st.metric(
            "Embedding dimension",
            stats["embedding_dim"],
        )

    except requests.RequestException:
        st.error("Backend unavailable")

st.subheader("Upload a Query Image")

uploaded_file = st.file_uploader(
    "Select an image",
    type=["jpg", "jpeg", "png", "webp", "bmp"],
)

if uploaded_file is not None:
    content = uploaded_file.getvalue()

    if len(content) > 25 * 1024 * 1024:
        st.error("Image exceeds the 25 MiB limit.")
        st.stop()

    try:
        with Image.open(BytesIO(content)) as image:
            if image.width * image.height > 25_000_000:
                st.error("Image dimensions are too large.")
                st.stop()

            preview = image.convert("RGB")
            preview.thumbnail((500, 500))

    except (UnidentifiedImageError, OSError):
        st.error("Invalid image.")
        st.stop()

    st.image(
        preview,
        caption="Query image",
        width=350,
    )

    if st.button(
        "Find Similar Images",
        type="primary",
    ):
        form_data = {
            "top_k": top_k,
        }

        if use_threshold:
            form_data["score_threshold"] = threshold

        files = {
            "file": (
                uploaded_file.name,
                content,
                uploaded_file.type,
            )
        }

        start = time.perf_counter()

        try:
            with st.spinner("Searching visual assets..."):
                response = requests.post(
                    f"{API_URL}/retrieval/search-by-image",
                    files=files,
                    data=form_data,
                    timeout=180,
                )

                response.raise_for_status()

            elapsed = time.perf_counter() - start

            st.session_state["search_result"] = {
                "data": response.json(),
                "elapsed": elapsed,
                "query": content,
            }

        except requests.RequestException as exc:
            st.session_state.pop("search_result", None)
            st.error(f"Search failed: {exc}")

    saved = st.session_state.get("search_result")

    if saved and saved["query"] == content:
        data = saved["data"]

        st.divider()

        st.subheader("Similar Images")

        col1, col2 = st.columns(2)

        col1.metric(
            "Retrieved assets",
            data["count"],
        )

        col2.metric(
            "Search response time",
            f"{saved['elapsed']:.2f} s",
        )

        results = data["results"]

        if not results:
            st.info("No matching images found.")

        for start in range(0, len(results), 3):
            columns = st.columns(3)

            for column, result in zip(
                columns,
                results[start : start + 3],
                strict=False,
            ):
                with column:
                    try:
                        thumbnail = requests.get(
                            f"{API_URL}/retrieval/thumbnail/{result['asset_id']}",
                            timeout=10,
                        )

                        thumbnail.raise_for_status()

                        st.image(
                            thumbnail.content,
                            use_container_width=True,
                        )

                    except requests.RequestException:
                        st.warning("Preview unavailable")

                    st.caption(result["filename"])

                    st.metric(
                        "Cosine similarity",
                        f"{result['score']:.4f}",
                    )

                    with st.expander("Asset details"):
                        st.json(result)

st.divider()

st.caption("Visual Asset Intelligence | DINOv2 · FastAPI · Qdrant · Streamlit")
