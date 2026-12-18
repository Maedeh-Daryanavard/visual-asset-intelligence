"""Browse asset metadata without modifying the registered library."""

import streamlit as st

from frontend.api_client import ApiError
from frontend.ui import (
    FORMATS,
    ORIENTATIONS,
    get_client,
    init_page,
    selected_filters,
    show_thumbnail,
    use_asset_for_aesthetics,
    use_asset_for_assistant,
    use_asset_for_recommendation,
    use_asset_for_search,
)

init_page(
    "Asset Explorer",
    "Browse registered images and choose a reference for visual search.",
    "🗂️",
)
client = get_client()

if "explorer_filters" not in st.session_state:
    st.session_state["explorer_filters"] = {"limit": 12}
    st.session_state["explorer_offset"] = 0

current = st.session_state["explorer_filters"]
with st.form("asset_filters"):
    cols = st.columns([2, 1, 1, 1])
    filename = cols[0].text_input(
        "Filename contains",
        value=current.get("filename", ""),
        max_chars=100,
        key="explorer_filename",
    )
    image_format = cols[1].selectbox(
        "Format",
        FORMATS,
        index=FORMATS.index(current.get("image_format", "Any")),
        key="explorer_format",
    )
    orientation = cols[2].selectbox(
        "Orientation",
        ORIENTATIONS,
        index=ORIENTATIONS.index(current.get("orientation", "Any")),
        key="explorer_orientation",
    )
    page_sizes = (12, 24, 48)
    limit = cols[3].selectbox(
        "Page size",
        page_sizes,
        index=page_sizes.index(current["limit"]),
        key="explorer_page_size",
    )
    applied = st.form_submit_button("Apply filters", type="primary")

if applied:
    params = selected_filters(image_format, orientation)
    if filename.strip():
        params["filename"] = filename.strip()
    params["limit"] = limit
    st.session_state["explorer_filters"] = params
    st.session_state["explorer_offset"] = 0

params = dict(st.session_state["explorer_filters"])
limit = params["limit"]
offset = st.session_state["explorer_offset"]

try:
    page = client.get("/assets", offset=offset, **params)
except ApiError as exc:
    st.error(str(exc))
    st.stop()

total = page["total"]
assets = page["assets"]
if offset and offset >= total:
    st.session_state["explorer_offset"] = max(0, ((total - 1) // limit) * limit)
    st.rerun()

start = offset + 1 if assets else 0
st.subheader(f"{total:,} matching assets")
st.caption(f"Showing {start:,}–{offset + len(assets):,}")

if not assets:
    st.info("No images match the applied filters.")

for start in range(0, len(assets), 4):
    columns = st.columns(4)
    for column, asset in zip(columns, assets[start : start + 4], strict=False):
        with column, st.container(border=True):
            show_thumbnail(client, asset["asset_id"], gallery_key=asset["asset_id"])
            st.text(asset["filename"])
            st.caption(
                f"{asset['width']} × {asset['height']} · {asset['image_format']}"
            )
            st.caption(f"{asset['file_size_bytes'] / 1024:,.1f} KiB")
            if st.button(
                "Ask assistant",
                key=f"ask_{asset['asset_id']}",
                type="primary",
                use_container_width=True,
            ):
                use_asset_for_assistant(asset["asset_id"], client.base_url)
            with st.expander("Analyze or search"):
                if st.button("Use in search", key=f"pick_{asset['asset_id']}"):
                    use_asset_for_search(asset["asset_id"])
                if st.button("Aesthetic analysis", key=f"iaqa_{asset['asset_id']}"):
                    use_asset_for_aesthetics(asset["asset_id"])
                if st.button("Recommend", key=f"rec_{asset['asset_id']}"):
                    use_asset_for_recommendation(asset["asset_id"])
            with st.expander("Metadata"):
                st.json(asset)

previous, middle, following = st.columns([1, 2, 1])
if previous.button("Previous", disabled=offset == 0):
    st.session_state["explorer_offset"] = max(0, offset - limit)
    st.rerun()
middle.caption(f"Page {offset // limit + 1} of {max(1, (total + limit - 1) // limit)}")
if following.button("Next", disabled=offset + limit >= total):
    st.session_state["explorer_offset"] = offset + limit
    st.rerun()
