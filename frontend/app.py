"""Home page of the Visual Asset Intelligence dashboard."""

import streamlit as st

from frontend.api_client import ApiError
from frontend.ui import get_client, init_page, number

init_page(
    "Visual Asset Intelligence",
    "Explore, retrieve and evaluate visual assets with context-aware AI.",
    "🖼️",
)
client = get_client()

st.subheader("Library overview")
st.button("Refresh status")

try:
    client.get("/health")
except ApiError as exc:
    st.error(str(exc))
    st.code(
        "python -m uvicorn visual_asset_intelligence.main:app "
        "--host 127.0.0.1 --port 8000",
        language="powershell",
    )
else:
    st.success("Backend connected")

    def load_stats(path):
        try:
            return client.get(path), None
        except ApiError as exc:
            return {}, str(exc)

    visual, visual_error = load_stats("/retrieval/stats")
    semantic, semantic_error = load_stats("/retrieval/semantic-stats")
    aesthetics, aesthetic_error = load_stats("/aesthetics/stats")
    _, recommendation_error = load_stats("/recommendation/stats")

    cols = st.columns(4)
    cols[0].metric("Registered assets", number(aesthetics.get("total_assets")))
    cols[1].metric("DINOv2 vectors", number(visual.get("indexed_assets")))
    cols[2].metric("CLIP vectors", number(semantic.get("indexed_assets")))
    cols[3].metric(
        "Aesthetic coverage",
        number(aesthetics.get("coverage_percent"), "%", 1),
    )
    st.caption("Live counts from the connected services, not benchmark dataset sizes.")

    with st.expander("Service status", expanded=True):
        services = (
            ("Visual retrieval", visual_error, "DINOv2"),
            ("Semantic retrieval", semantic_error, "CLIP"),
            ("Aesthetic intelligence", aesthetic_error, "Scene-aware IAQA"),
            ("Recommendation", recommendation_error, "Ranking engine"),
        )
        for name, error, description in services:
            left, right = st.columns([1, 2])
            left.write(name)
            if error:
                right.warning(error)
            else:
                right.write(f"{description} · stats available")

st.subheader("Workspace")
columns = st.columns(3)
with columns[0], st.container(border=True):
    st.markdown("**Asset explorer**")
    st.write("Browse the registered library and inspect image metadata.")
    st.page_link("pages/0_Asset_Explorer.py", label="Browse assets")
with columns[1], st.container(border=True):
    st.markdown("**Intelligent search**")
    st.write("Retrieve images using visual similarity, text, or both.")
    st.page_link("pages/1_Intelligent_Search.py", label="Search images")
with columns[2], st.container(border=True):
    st.markdown("**Aesthetic intelligence**")
    st.write("Analyze aesthetic quality, attributes and scene context.")
    st.page_link("pages/2_Aesthetic_Intelligence.py", label="Analyze image")

columns = st.columns(3)
with columns[0], st.container(border=True):
    st.markdown("**Explainable recommendations**")
    st.write("Rank images by relevance, aesthetics, context and preferences.")
    st.page_link("pages/3_Recommendations.py", label="Get recommendations")
with columns[1], st.container(border=True):
    st.markdown("**Preference profiles**")
    st.write("Create and manage explicit aesthetic preferences.")
    st.page_link("pages/4_Preference_Profiles.py", label="Manage profiles")
with columns[2], st.container(border=True):
    st.markdown("**Evaluation analytics**")
    st.write("Explore the published comparative benchmark and limitations.")
    st.page_link("pages/5_Evaluation_Analytics.py", label="View evaluation")

with st.container(border=True):
    st.markdown("**AI assistant**")
    st.write("Explore natural-language image tools and document sources.")
    st.page_link("pages/6_AI_Assistant.py", label="Open AI assistant")

st.divider()
st.caption("DINOv2 · CLIP · Scene-aware IAQA · PostgreSQL · Qdrant · FastAPI")
