"""Live overview and navigation for Visual Asset Intelligence."""

import streamlit as st

from frontend.api_client import ApiError
from frontend.ui import get_client, init_page, number

TITLE = "Visual Asset Intelligence"
init_page(TITLE, "", "🖼️", home=True)
st.title(TITLE)
client = get_client()


def load_stats(path, **params):
    try:
        return client.get(path, **params), None
    except ApiError as exc:
        return {}, str(exc)


_, health_error = load_stats("/health")
connected = health_error is None
visual, visual_error = {}, health_error
semantic, semantic_error = {}, health_error
aesthetics, aesthetic_error = {}, health_error
recommendation_error = health_error
assistant, assistant_error = {}, health_error
rag, rag_error = {}, health_error

if connected:
    visual, visual_error = load_stats("/retrieval/stats")
    semantic, semantic_error = load_stats("/retrieval/semantic-stats")
    aesthetics, aesthetic_error = load_stats("/aesthetics/stats")
    _, recommendation_error = load_stats("/recommendation/stats")
    assistant, assistant_error = load_stats("/assistant/config")
    rag, rag_error = load_stats("/rag/config")

left, right = st.columns([3, 1])
with left:
    if connected:
        st.success("Backend connected")
    else:
        st.error("Backend unavailable")
with right:
    st.button("Refresh status", use_container_width=True)
if not connected:
    st.text(health_error)
    with st.expander("Local backend startup"):
        st.code(
            "python -m uvicorn visual_asset_intelligence.main:app "
            "--host 127.0.0.1 --port 8000",
            language="powershell",
        )

st.subheader("Library overview")
cols = st.columns(4)
cols[0].metric("Registered assets", number(aesthetics.get("total_assets")))
cols[1].metric("DINOv2 vectors", number(visual.get("indexed_assets")))
cols[2].metric("CLIP vectors", number(semantic.get("indexed_assets")))
cols[3].metric("Aesthetic coverage", number(aesthetics.get("coverage_percent"), "%", 1))
st.caption("Live counts from connected services, not benchmark dataset sizes.")

st.subheader("Workspace")
tiles = (
    (
        "assistant",
        "AI Assistant",
        "Ask about visual assets or indexed documents.",
        "pages/6_AI_Assistant.py",
        ":material/auto_awesome:",
    ),
    (
        "search",
        "Intelligent Search",
        "Retrieve images using text, image similarity or both.",
        "pages/1_Intelligent_Search.py",
        ":material/search:",
    ),
    (
        "explorer",
        "Asset Explorer",
        "Browse images and metadata.",
        "pages/0_Asset_Explorer.py",
        ":material/photo_library:",
    ),
    (
        "aesthetics",
        "Aesthetic Intelligence",
        "Inspect predicted quality, attributes and scene context.",
        "pages/2_Aesthetic_Intelligence.py",
        ":material/palette:",
    ),
    (
        "recommendations",
        "Recommendations",
        "Rank images by relevance, aesthetics and context.",
        "pages/3_Recommendations.py",
        ":material/star:",
    ),
    (
        "preferences",
        "Preference Profiles",
        "Manage reusable aesthetic preferences.",
        "pages/4_Preference_Profiles.py",
        ":material/tune:",
    ),
    (
        "xai",
        "Explainable AI",
        "Inspect ranking decisions, what-if scenarios and visual evidence.",
        "pages/7_Explainable_AI.py",
        ":material/insights:",
    ),
    (
        "analytics",
        "Evaluation Analytics",
        "Explore comparative benchmarks and efficiency.",
        "pages/5_Evaluation_Analytics.py",
        ":material/bar_chart:",
    ),
)
# Native navigation: the two most direct entry points get more space.
# The same routes and no decorative images or invented results.
for row in (tiles[:2], tiles[2:5], tiles[5:]):
    for col, (key, title, detail, path, icon) in zip(
        st.columns(len(row)), row, strict=True
    ):
        with col, st.container(key=f"vai_tile_{key}"):
            st.page_link(path, label=title, icon=icon)
            st.caption(detail)


def configured_status(config):
    if config.get("enabled") is True:
        return "Configured"
    if config.get("enabled") is False:
        return "Disabled"
    return "Unknown"


with st.expander("Service status", expanded=False):
    for name, error, status in (
        ("Visual retrieval", visual_error, "DINOv2 · stats available"),
        ("Semantic retrieval", semantic_error, "CLIP · stats available"),
        (
            "Aesthetic intelligence",
            aesthetic_error,
            "Scene-aware IAQA · stats available",
        ),
        ("Recommendation", recommendation_error, "Ranking engine · stats available"),
        ("AI assistant", assistant_error, configured_status(assistant)),
        ("Document intelligence", rag_error, configured_status(rag)),
    ):
        label, detail = st.columns([1, 2])
        label.write(name)
        if error:
            detail.warning(error)
        else:
            detail.write(status)
