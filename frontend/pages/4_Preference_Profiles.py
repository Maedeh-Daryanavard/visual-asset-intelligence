"""Create, inspect, update and explicitly delete aesthetic preference profiles."""

import streamlit as st

from frontend.api_client import ApiError
from frontend.preference_widgets import preference_inputs
from frontend.recommendation_payloads import build_profile_payload
from frontend.ui import get_client, init_page

init_page(
    "Preference Profiles",
    "Manage reusable aesthetic preferences for personalized recommendation.",
    "🎛️",
)
client = get_client()

notice = st.session_state.pop("profile_notice", None)
if notice:
    st.success(notice)

limit = 25
offset = st.session_state.setdefault("profile_offset", 0)
try:
    page = client.get("/profiles", limit=limit, offset=offset)
except ApiError as exc:
    st.error(str(exc))
    st.stop()

total = page["total"]
if offset and offset >= total:
    st.session_state["profile_offset"] = max(0, ((total - 1) // limit) * limit)
    st.rerun()

st.metric("Stored profiles", total)
left, middle, right = st.columns([1, 2, 1])
if left.button("Previous", disabled=offset == 0):
    st.session_state["profile_offset"] = max(0, offset - limit)
    st.rerun()
middle.caption(f"Page {offset // limit + 1} of {max(1, (total + limit - 1) // limit)}")
if right.button("Next", disabled=offset + limit >= total):
    st.session_state["profile_offset"] = offset + limit
    st.rerun()

profiles = {row["profile_id"]: row for row in page["profiles"]}
options = [None, *profiles]
selected_id = st.selectbox(
    "Profile to manage",
    options,
    format_func=lambda value: (
        "Create a new profile"
        if value is None
        else f"{profiles[value]['name']} · {value[:8]}"
    ),
)
current = profiles.get(selected_id)
prefix = f"profile_{selected_id}_{current['updated_at']}" if current else "profile_new"
with st.container(border=True):
    st.subheader("Edit profile" if current else "New profile")
    name = st.text_input(
        "Profile name",
        value=current["name"] if current else "",
        max_chars=100,
        key=f"{prefix}_name",
    )
    preferences = preference_inputs(prefix, current["preferences"] if current else None)
    label = "Update profile" if current else "Create profile"
    if st.button(label, type="primary"):
        try:
            payload = build_profile_payload(name, preferences)
            if current:
                result = client.put(f"/profiles/{selected_id}", payload)
                message = f"Updated profile: {result['name']}"
            else:
                result = client.post("/profiles", payload)
                message = f"Created profile: {result['name']}"
            # Do not edit widget state after it has been instantiated.
            st.session_state["profile_notice"] = message
            st.rerun()
        except (ValueError, ApiError) as exc:
            st.error(str(exc))

if current:
    with st.expander("Stored profile metadata"):
        st.code(current["profile_id"])
        st.caption(f"Created: {current['created_at']}")
        st.caption(f"Updated: {current['updated_at']}")
        st.dataframe(current["preferences"], hide_index=True)
    with st.expander("Delete profile"):
        st.warning("Deleting the profile removes its saved preferences.")
        confirmed = st.checkbox(
            f"Confirm deletion of {current['name']}",
            key=f"delete_confirm_{selected_id}",
        )
        if st.button(
            "Delete selected profile",
            disabled=not confirmed,
            key=f"delete_{selected_id}",
        ):
            try:
                client.delete(f"/profiles/{selected_id}")
                st.session_state["profile_notice"] = "Profile deleted."
                st.rerun()
            except ApiError as exc:
                st.error(str(exc))

st.page_link("pages/3_Recommendations.py", label="Use profiles in recommendations")
