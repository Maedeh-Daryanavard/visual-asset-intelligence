"""Render bounded assistant evidence without treating it as generated facts."""

import re

import streamlit as st

from frontend.assistant_state import Turn
from frontend.ui import number, show_thumbnail

TOOL_LABELS = {
    "image_search": "Semantic image search",
    "visual_similarity": "Visual similarity",
    "asset_details": "Asset details",
    "aesthetic_results": "Stored aesthetic predictions",
    "visual_metadata": "Stored VLM observations",
    "recommend_images": "Context-aware recommendations",
    "catalog_query": "Read-only catalog query",
}

STATUS_LABELS = {
    "awaiting_confirmation": "Review required",
    "clarify": "Clarification needed",
    "unsupported": "Unsupported request",
    "unavailable": "Tool unavailable",
    "completed": "Operation completed",
    "cancelled": "Cancelled",
    "expired": "Approval expired",
    "error": "Request failed",
    "outcome_unconfirmed": "Outcome not verified",
}


def choose_asset(asset_id):
    st.session_state["assistant_asset_id"] = asset_id


def valid_asset_id(value):
    return isinstance(value, str) and re.fullmatch(r"[a-f0-9]{64}", value) is not None


def _image_cards(client, rows, key, *, allow_pick):
    usable = [
        row
        for row in rows[:10]
        if isinstance(row, dict) and valid_asset_id(row.get("asset_id"))
    ]
    for start in range(0, len(usable), 3):
        columns = st.columns(3)
        for offset, (column, row) in enumerate(
            zip(columns, usable[start : start + 3], strict=False)
        ):
            asset_id = row["asset_id"]
            with column, st.container(border=True):
                show_thumbnail(client, asset_id, gallery_key=f"{key}_{start + offset}")
                st.text(str(row.get("filename") or "Indexed asset")[:512])
                for field, label in (
                    ("similarity_score", "Similarity"),
                    ("recommendation_score", "Recommendation"),
                    ("aesthetic_score", "Stored aesthetic score"),
                    ("overall_aesthetic_score", "Stored aesthetic score"),
                ):
                    value = row.get(field)
                    if isinstance(value, (float, int)) and not isinstance(value, bool):
                        st.metric(label, number(value, precision=4))
                if row.get("scene_label") is not None:
                    st.text(f"Predicted scene: {row['scene_label']}")
                st.button(
                    "Use as image context",
                    key=f"{key}_{start + offset}",
                    on_click=choose_asset,
                    args=(asset_id,),
                    disabled=not allow_pick,
                )


def _render_tool(client, result, key, *, show_images, allow_pick):
    data = result.data
    st.text(f"Tool: {TOOL_LABELS[result.name]}")
    if isinstance(data.get("source"), str):
        st.text(f"Evidence source: {data['source']}")
    if data.get("status") in ("not_found", "no_evidence"):
        st.info("No matching stored evidence is available.")
    elif result.name == "visual_metadata":
        st.caption("Model-generated visual observations; not verified facts.")
        rows = data.get("results", [])
        if isinstance(rows, list):
            for row in rows[:10]:
                if not isinstance(row, dict):
                    continue
                with st.container(border=True):
                    st.text(str(row.get("caption", "")))
                    st.text(f"Review status: {row.get('review_status', 'unknown')}")
                    st.text(f"Model: {row.get('model_name', 'unknown')}")
                    if row.get("generated_scene_label") is not None:
                        st.text(f"Generated scene: {row['generated_scene_label']}")
                    objects = row.get("generated_objects")
                    if isinstance(objects, list):
                        st.text("Generated objects: " + ", ".join(map(str, objects)))
                    if row.get("caption_projection_truncated"):
                        st.caption("Caption truncated in this evidence projection.")
    elif result.name == "aesthetic_results":
        prediction = data.get("prediction")
        st.caption("Stored model predictions, not human aesthetic judgments.")
        if isinstance(prediction, dict):
            score = prediction.get("overall_score")
            if isinstance(score, (int, float)) and not isinstance(score, bool):
                st.metric("Overall aesthetic score", number(score, precision=4))
            scene = prediction.get("scene")
            if isinstance(scene, dict):
                st.text(f"Predicted scene: {scene.get('label', 'unknown')}")
            attributes = prediction.get("attributes")
            if isinstance(attributes, list):
                st.dataframe(attributes[:11], hide_index=True)
            st.text(f"Model version: {prediction.get('model_version', 'unknown')}")
            if show_images:
                _image_cards(client, [prediction], key, allow_pick=allow_pick)
    elif result.name == "asset_details":
        asset = data.get("asset")
        if isinstance(asset, dict):
            st.text(str(asset.get("filename", "Indexed asset")))
            if show_images:
                _image_cards(client, [asset], key, allow_pick=allow_pick)
    elif result.name == "catalog_query":
        st.caption("Read-only database evidence from the configured catalog.")
        rows = data.get("rows")
        if isinstance(rows, list):
            if rows and all(isinstance(row, dict) for row in rows):
                st.dataframe(rows[:11], hide_index=True)
                if show_images:
                    _image_cards(client, rows, key, allow_pick=allow_pick)
            else:
                st.info("No matching catalog rows.")
    elif result.name in ("image_search", "visual_similarity", "recommend_images"):
        rows = data.get("results")
        if isinstance(rows, list):
            st.write(f"{len(rows)} retrieved assets")
            if not rows:
                st.info("No matching images.")
            elif show_images:
                _image_cards(client, rows, key, allow_pick=allow_pick)
            else:
                st.caption("Earlier result; expand the evidence below.")
        if result.name == "recommend_images":
            st.caption(
                "These recommendations do not use a personal preference profile."
            )
    with st.expander("Structured tool evidence"):
        st.json(data, expanded=False)


def _source_excerpt(source):
    st.text(f"{source.source} · lines {source.line_start}–{source.line_end}")
    st.text(source.text)
    st.caption("Exact indexed document excerpt")
    st.json(source.model_dump(mode="json", exclude={"text"}), expanded=False)


def _render_documents(result):
    if result.status == "answered":
        st.warning("Experimental extractive answer — relevance is not guaranteed.")
        st.text(result.answer)
        st.subheader("Answer citation")
        for citation in result.citations:
            _source_excerpt(citation)
    elif result.status == "abstained":
        st.info("The experimental reader did not select a supported answer.")
    else:
        st.info("Document search results — no answer was generated.")
    if result.answer_notice:
        st.text(result.answer_notice)
    st.subheader("Related document sources")
    st.text(result.related_sources_notice)
    for source in result.related_sources:
        with st.expander(f"Source {source.retrieval_rank}"):
            _source_excerpt(source)
    if not result.related_sources:
        st.caption("No related document chunks.")
    with st.expander("Retrieval provenance"):
        st.json(
            {
                "corpus_sha256": result.corpus_sha256,
                "index_sha256": result.index_sha256,
                "elapsed_ms": result.elapsed_ms,
                "reader": result.reader.model_dump(mode="json")
                if result.reader
                else None,
            },
            expanded=False,
        )


def render_turn(client, turn: Turn, index, *, show_images, allow_pick):
    with st.chat_message("user"):
        st.text(turn.message)
        st.caption(
            "Document intelligence" if turn.mode == "documents" else "Image catalog"
        )
        if turn.context:
            with st.expander("Explicit request context"):
                st.json(turn.context, expanded=False)
    with st.chat_message("assistant"):
        st.markdown(f"**{STATUS_LABELS[turn.status]}**")
        if turn.plan is not None:
            st.text(turn.plan.reason)
            st.caption(f"Routing source: {turn.plan.source}")
            if turn.plan.model_failed:
                st.warning("The optional model proposal was unavailable or invalid.")
            if turn.plan.tool_call is not None:
                st.text(f"Proposed tool: {TOOL_LABELS[turn.plan.tool_call.name]}")
                st.json(turn.plan.tool_call.arguments)
        if turn.notice:
            st.text(turn.notice)
        if turn.result is not None:
            _render_tool(
                client,
                turn.result,
                f"assistant_image_{index}",
                show_images=show_images,
                allow_pick=allow_pick,
            )
        if turn.documents is not None:
            _render_documents(turn.documents)
