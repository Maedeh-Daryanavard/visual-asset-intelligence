"""Local conversational workspace for guarded image and document intelligence."""

import streamlit as st
from pydantic import ValidationError

from frontend.api_client import ApiError
from frontend.assistant_client import (
    AssistantClient,
    build_agent_request,
    safe_validation_message,
)
from frontend.assistant_state import session_for_backend
from frontend.assistant_views import render_turn
from frontend.ui import get_client, init_page
from visual_asset_intelligence.schemas.document_rag import RagQuery

init_page(
    "AI Assistant",
    "Search the image catalog or project documentation in natural language.",
    "💬",
)
client = get_client()
api = AssistantClient(client)
prior = st.session_state.get("assistant_conversation")
session = session_for_backend(prior, api.backend)
if prior is not None and prior is not session:
    st.session_state.pop("assistant_asset_id", None)
    st.info("Backend changed; previous conversation and approval were discarded.")
st.session_state["assistant_conversation"] = session
session.expire()

assistant_config = None
rag_config = None
try:
    assistant_config = api.configuration()
except ApiError:
    st.sidebar.warning("Image assistant configuration unavailable.")
try:
    rag_config = api.rag_configuration()
except ApiError:
    st.sidebar.warning("Document intelligence configuration unavailable.")

assistant_enabled = bool(assistant_config and assistant_config.enabled)
rag_enabled = bool(rag_config and rag_config.enabled)
with st.sidebar:
    st.subheader("Assistant settings")
    st.caption(
        "Image assistant: "
        + (
            assistant_config.routing_mode or "configured"
            if assistant_enabled
            else "disabled"
        )
    )
    st.caption("Documents: " + ("configured" if rag_enabled else "disabled"))
    mode = st.radio(
        "Workspace",
        ("Image catalog", "Documents"),
        key="assistant_workspace",
        disabled=session.has_pending,
    )
    document_mode = mode == "Documents"
    rag_mode = "search"
    asset_id = ""
    top_k = None
    target_scene = None
    if document_mode:
        options = ["Search sources"]
        if rag_enabled and rag_config.experimental_qa_enabled:
            options.append("Experimental extractive QA")
        selected = st.radio("Document mode", options, key="assistant_document_mode")
        if selected == "Experimental extractive QA":
            rag_mode = "experimental_qa"
            st.caption("The reader can abstain or select an incorrect span.")
    else:
        selected_asset = st.session_state.get("pending_assistant_asset")
        if selected_asset and not session.has_pending:
            st.session_state.pop("pending_assistant_asset")
            if selected_asset["backend"] == api.backend:
                st.session_state["assistant_asset_id"] = selected_asset["asset_id"]
        asset_id = st.text_input(
            "Indexed asset ID (optional)",
            max_chars=64,
            key="assistant_asset_id",
            disabled=session.has_pending,
            help="Choose an image in Asset Explorer or paste its asset ID.",
        )
        limit = st.selectbox(
            "Result limit",
            ["Use request/default", *range(1, 11)],
            disabled=session.has_pending,
            key="assistant_result_limit",
        )
        if isinstance(limit, int):
            top_k = limit
        scene = st.selectbox(
            "Target scene (optional)",
            [
                "None",
                "animal",
                "architecture",
                "cityscape",
                "human",
                "indoor",
                "landscape",
                "night",
                "other",
                "plant",
                "static",
            ],
            disabled=session.has_pending,
            key="assistant_target_scene",
        )
        if scene != "None":
            target_scene = scene
        st.caption("Clear optional context for unrelated or conflicting questions.")
    if st.button("Clear conversation", disabled=session.has_pending):
        session.clear()
        st.rerun()

enabled = rag_enabled if document_mode else assistant_enabled
if not enabled:
    st.info("This workspace is disabled or unavailable on the connected backend.")
with st.expander("Example questions", expanded=not session.history):
    if document_mode:
        st.text("How long is an unconfirmed assistant plan valid?")
        st.text("What upper bound on decoded image pixel count is enforced?")
    else:
        st.text("Find images of snowy mountains")
        st.text("Recommend images of landscapes")
        st.text("How many images are in the catalog?")
        st.text("Show the top 3 landscape images by aesthetic score")
        st.text("With an indexed asset ID: Show details / Find similar images")
        st.text("With an indexed asset ID: Aesthetic score / Visual metadata")
st.caption(
    "This local workspace retains recent turns for display, not LLM memory. "
    "Image tools require explicit confirmation; document search is read-only."
)

for index, turn in enumerate(session.history):
    render_turn(
        client,
        turn,
        index,
        show_images=index == len(session.history) - 1,
        allow_pick=not session.has_pending and not document_mode,
    )

if session.has_pending:
    with st.container(border=True, key="vai_approval"):
        st.warning("Review the proposed tool and exact arguments before confirming.")
        st.caption(f"Local approval time remaining: {session.remaining_seconds()} s")
        left, right = st.columns(2)
        if left.button(
            "Confirm and execute",
            type="primary",
            key="assistant_confirm",
            disabled=not assistant_enabled,
        ):
            with st.spinner("Executing the confirmed tool…"):
                try:
                    session.confirm(api)
                except ValueError as exc:
                    st.text(str(exc))
            st.rerun()
        if right.button("Cancel plan", key="assistant_cancel"):
            try:
                session.cancel(api)
            except ValueError as exc:
                st.text(str(exc))
            st.rerun()

message = st.chat_input(
    "Ask about the documents" if document_mode else "Ask about your image catalog",
    max_chars=512,
    disabled=not enabled or session.has_pending,
    key="assistant_chat_input",
)
if message:
    try:
        if document_mode:
            query = RagQuery(question=message, mode=rag_mode)
            with st.spinner("Retrieving indexed documents…"):
                session.query_documents(api, query)
        else:
            request = build_agent_request(
                message, asset_id=asset_id, top_k=top_k, target_scene=target_scene
            )
            with st.spinner("Preparing a read-only plan…"):
                session.preview(api, request)
    except ValidationError as exc:
        st.error(safe_validation_message(exc))
    except ValueError as exc:
        st.text(str(exc))
    else:
        st.rerun()
