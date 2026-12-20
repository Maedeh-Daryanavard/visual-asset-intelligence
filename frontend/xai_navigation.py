"""One-shot, backend-bound navigation between dashboard workspaces."""

from frontend.xai_client import fingerprint, session_evidence, visual_request

PENDING = "pending_xai_navigation"
RANKING = "Ranking explanations"
VISUAL = "Visual LIME"
LAST_RESPONSE = "Last generated recommendation"
UPLOAD_RESPONSE = "Upload recorded response"
BACKEND = "xai_navigation_backend"
FOCUS = "xai_rank_focus"
SOURCE = "xai_evidence_source"
ASSET = "xai_visual_asset"
VERSION = "xai_visual_version"


def evidence_prefix(backend, evidence):
    return f"xai_{fingerprint([backend, evidence])[:20]}"


def ranking_handoff(saved, backend, rank):
    """Describe the selected row of a complete recorded ranking response."""
    evidence = session_evidence(saved, backend)
    if evidence is None or type(rank) is not int or not 1 <= rank <= evidence["count"]:
        raise ValueError("No matching recorded recommendation asset.")
    row = evidence["results"][rank - 1]
    return {
        "backend": backend,
        "workspace": RANKING,
        "evidence_sha256": fingerprint(evidence),
        "rank": rank,
        "asset_id": row["asset_id"],
    }


def visual_handoff(asset_id, model_version, backend):
    """Only hand off a stored prediction with an explicitly pinned model version."""
    if not model_version:
        raise ValueError("A pinned stored prediction is required for Visual LIME.")
    request = visual_request(asset_id=asset_id, model_version=model_version)
    return {
        "backend": backend,
        "workspace": VISUAL,
        "asset_id": request["asset_id"],
        "model_version": request["model_version"],
    }


def recommendation_visual_handoff(row, backend):
    if (
        not isinstance(row, dict)
        or row.get("aesthetic_prediction_available") is not True
    ):
        raise ValueError("This recommendation has no stored aesthetic prediction.")
    return visual_handoff(
        row.get("asset_id"), row.get("aesthetic_model_version"), backend
    )


def aesthetic_visual_handoff(saved, backend, asset_id):
    """Reject uploaded, mismatched and stale aesthetic result records."""
    if (
        not isinstance(saved, dict)
        or saved.get("identity") != ("stored", asset_id, backend)
        or not isinstance(saved.get("prediction"), dict)
        or saved["prediction"].get("asset_id") != asset_id
    ):
        raise ValueError("Select and load a matching stored aesthetic prediction.")
    return visual_handoff(asset_id, saved["prediction"].get("model_version"), backend)


def initialize_navigation(state, backend):
    """Consume pending navigation before any Streamlit widgets are instantiated.

    A valid handoff sets controls only. It never calls an API or a model.
    A mismatched handoff is discarded and reported by the destination page.
    """
    previous = state.get(BACKEND)
    if previous is not None and previous != backend:
        for key in ("xai_workspace", SOURCE, ASSET, VERSION, FOCUS, "xai_results"):
            state.pop(key, None)
    state[BACKEND] = backend

    handoff = state.pop(PENDING, None)
    if handoff is None:
        return None
    if not isinstance(handoff, dict) or handoff.get("backend") != backend:
        raise ValueError("XAI selection belongs to a different backend.")

    workspace = handoff.get("workspace")
    if workspace == RANKING:
        saved = state.get("dashboard_recommendations")
        # Revalidate the precise source snapshot and its selected rank.
        expected = ranking_handoff(saved, backend, handoff.get("rank"))
        if handoff != expected:
            raise ValueError(
                "The recorded recommendation changed. Select the asset again."
            )
        evidence = session_evidence(saved, backend)
        prefix = evidence_prefix(backend, evidence)
        state["xai_workspace"] = RANKING
        state[SOURCE] = LAST_RESPONSE
        state[f"{prefix}_operation"] = "attribution"
        state[f"{prefix}_target_rank"] = expected["rank"]
        state[FOCUS] = {"prefix": prefix, "rank": expected["rank"]}
        state.get("xai_results", {}).pop("attribution", None)
    elif workspace == VISUAL:
        expected = visual_handoff(
            handoff.get("asset_id"), handoff.get("model_version"), backend
        )
        if handoff != expected:
            raise ValueError("Invalid Visual LIME selection.")
        state["xai_workspace"] = VISUAL
        state[ASSET] = expected["asset_id"]
        state[VERSION] = expected["model_version"]
        state.get("xai_results", {}).pop("visual", None)
    else:
        raise ValueError("Unknown XAI workspace.")
    return workspace
