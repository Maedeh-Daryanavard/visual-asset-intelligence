"""Common layout and image rendering for the dashboard."""

from pathlib import Path

import streamlit as st

from frontend.api_client import ApiClient, ApiError
from frontend.search_payloads import MODES

FORMATS = ("Any", "JPEG", "PNG", "WEBP", "BMP")
ORIENTATIONS = ("Any", "landscape", "portrait", "square")

STYLE = Path(__file__).with_name("theme.css").read_text(encoding="utf-8")


def init_page(title, subtitle, icon, *, home=False):
    st.set_page_config(
        page_title=f"{title} | Visual Asset Intelligence",
        page_icon=icon,
        layout="wide",
    )
    # Only the bundled stylesheet is injected; never interpolate API or user data.
    st.markdown(f"<style>{STYLE}</style>", unsafe_allow_html=True)
    if not home:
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


def show_thumbnail(client, asset_id, *, gallery_key=None):
    """Render a full image; keyed gallery previews receive consistent dimensions."""
    if gallery_key is not None:
        with st.container(key=f"vai_gallery_{gallery_key}"):
            _show_thumbnail(client, asset_id)
    else:
        _show_thumbnail(client, asset_id)


def _show_thumbnail(client, asset_id):
    try:
        st.image(thumbnail_bytes(client.base_url, asset_id))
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


def open_xai_selection(selection):
    """Navigate with validated, one-shot context; computation remains manual."""
    st.session_state["pending_xai_navigation"] = selection
    st.switch_page("pages/7_Explainable_AI.py")
