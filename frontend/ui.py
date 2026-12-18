"""Common layout and image rendering for the dashboard."""

import streamlit as st

from frontend.api_client import ApiClient, ApiError
from frontend.search_payloads import MODES

FORMATS = ("Any", "JPEG", "PNG", "WEBP", "BMP")
ORIENTATIONS = ("Any", "landscape", "portrait", "square")

STYLE = """
<style>
.block-container {max-width: 1440px; padding-top: 2rem; padding-bottom: 3rem;}
[data-testid="stMetric"] {
    border: 1px solid rgba(128,128,128,.25);
    border-radius: .65rem;
    padding: .8rem 1rem;
}
</style>
"""


def init_page(title, subtitle, icon):
    st.set_page_config(
        page_title=f"{title} | Visual Asset Intelligence",
        page_icon=icon,
        layout="wide",
    )
    st.markdown(STYLE, unsafe_allow_html=True)
    st.title(title)
    st.caption(subtitle)


def get_client():
    try:
        client = ApiClient()
    except ApiError as exc:
        st.error(str(exc))
        st.stop()
    st.sidebar.caption(f"API: {client.base_url}")
    return client


@st.cache_data(ttl=120, max_entries=256, show_spinner=False)
def thumbnail_bytes(base_url, asset_id):
    return ApiClient(base_url).thumbnail(asset_id)


def show_thumbnail(client, asset_id):
    try:
        st.image(
            thumbnail_bytes(client.base_url, asset_id),
        )
    except ApiError:
        st.caption("Preview unavailable")


def number(value, suffix="", precision=0):
    if value is None:
        return "—"
    return f"{value:,.{precision}f}{suffix}"


def use_asset_for_search(asset_id):
    st.session_state["search_mode"] = MODES[1]
    st.session_state["search_asset_id_indexed"] = asset_id
    st.switch_page("pages/1_Intelligent_Search.py")


def selected_filters(image_format, orientation):
    filters = {}
    if image_format != "Any":
        filters["image_format"] = image_format
    if orientation != "Any":
        filters["orientation"] = orientation
    return filters


def use_asset_for_aesthetics(asset_id):
    st.session_state["pending_aesthetic_asset"] = asset_id
    st.switch_page("pages/2_Aesthetic_Intelligence.py")


def use_asset_for_recommendation(asset_id):
    st.session_state["pending_recommendation_asset"] = asset_id
    st.switch_page("pages/3_Recommendations.py")


def use_asset_for_assistant(asset_id, backend):
    st.session_state["pending_assistant_asset"] = {
        "asset_id": asset_id,
        "backend": backend,
    }
    st.switch_page("pages/6_AI_Assistant.py")
