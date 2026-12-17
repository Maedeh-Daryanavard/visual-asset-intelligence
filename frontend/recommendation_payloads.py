"""Validate dashboard profile and recommendation requests with backend schemas."""

import json
import re
from hashlib import sha256
from typing import get_args

from visual_asset_intelligence.schemas.hybrid_search import HybridSearchRequest
from visual_asset_intelligence.schemas.preferences import (
    AttributeName,
    PreferenceProfile,
)
from visual_asset_intelligence.schemas.recommendation import RecommendationRequest

ATTRIBUTES = get_args(AttributeName)
QUERY_MODES = ("text", "indexed_image", "hybrid")


def validate_asset_id(value):
    """Reject invalid IDs before inserting them into API request paths."""
    value = value.strip()
    if not re.fullmatch(r"[a-f0-9]{64}", value):
        raise ValueError(
            "An asset ID must contain 64 lowercase hexadecimal characters."
        )
    return value


def build_profile_payload(name, preferences):
    """Use the same validation rules as the profile API."""
    return PreferenceProfile(name=name, preferences=preferences).model_dump(mode="json")


def build_recommendation_payload(
    *,
    mode,
    asset_id="",
    query="",
    top_k=5,
    retrieval_top_k=30,
    candidate_k=50,
    visual_weight=0.5,
    rrf_k=60,
    filters=None,
    model_name,
    model_version,
    weights,
    target_scene=None,
    context_mode="exact",
    missing_policy="retrieval_only",
    profile=None,
    profile_id=None,
    preference_missing_policy="strict",
):
    if mode not in QUERY_MODES:
        raise ValueError("Unsupported recommendation query mode.")
    indexed = mode in ("indexed_image", "hybrid")
    textual = mode in ("text", "hybrid")
    if textual and not query.strip():
        raise ValueError("Enter a text query.")
    asset = validate_asset_id(asset_id) if indexed else None
    visual = {"text": 0.0, "indexed_image": 1.0, "hybrid": visual_weight}[mode]
    retrieval = HybridSearchRequest(
        asset_id=asset,
        query=query.strip() if textual else None,
        top_k=retrieval_top_k,
        candidate_k=candidate_k,
        visual_weight=visual,
        semantic_weight=1.0 - visual,
        rrf_k=rrf_k,
        filters=filters or None,
        exclude_self=True,
    )
    request = RecommendationRequest(
        retrieval=retrieval,
        top_k=top_k,
        target_scene=target_scene,
        context_matching_mode=context_mode,
        weights=weights,
        aesthetic_model_name=model_name,
        aesthetic_model_version=model_version,
        missing_prediction_policy=missing_policy,
        preference_profile=profile,
        preference_profile_id=profile_id,
        preference_missing_policy=preference_missing_policy,
    )
    return request.model_dump(mode="json", exclude_none=True)


def request_identity(payload, version=None):
    """Invalidate stored results if a profile or request changes."""
    data = {"payload": payload, "profile_updated_at": version}
    return sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()
