"""Bounded evidence and response handling; no models or retrievers in the UI."""

import base64
import binascii
import hashlib
import io
import json

from PIL import Image
from pydantic import ValidationError

from frontend.api_client import ApiError
from visual_asset_intelligence.datasets.aadb import ATTRIBUTES
from visual_asset_intelligence.schemas.visual_xai import (
    VisualLimeRequest,
    VisualLimeResult,
)
from visual_asset_intelligence.schemas.xai import (
    MAX_BODY_BYTES,
    AttributionRequest,
    CounterfactualRequest,
    RankingEvidenceRequest,
    ShapRequest,
    WhatIfRequest,
    XaiConfig,
    XaiResult,
)

TARGETS = ("overall_score", *ATTRIBUTES)
OPERATIONS = {
    "attribution": ("/xai/ranking/attribution", AttributionRequest),
    "shap": ("/xai/ranking/shap", ShapRequest),
    "what_if": ("/xai/ranking/what-if", WhatIfRequest),
    "counterfactual": ("/xai/ranking/counterfactual", CounterfactualRequest),
}
METHODS = {
    "attribution": ("exact_additive_ranking_v1", "returned_recommendation_results"),
    "shap": (
        "exact_empirical_interventional_shap_v1",
        "fixed_policy_returned_candidates_same_response",
    ),
    "what_if": ("recorded_candidate_what_if_v1", "recorded_returned_candidates_only"),
    "counterfactual": (
        "minimal_one_feature_grid_counterfactual_v1",
        "recorded_returned_candidates_only",
    ),
}
MAX_PNG_BYTES = 600 * 1024


def canonical(value):
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def fingerprint(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def _unique_pairs(pairs):
    output = {}
    for key, value in pairs:
        if key in output:
            raise ValueError("Duplicate JSON field.")
        output[key] = value
    return output


def _nonfinite(_value):
    raise ValueError("Nonfinite JSON value.")


def recorded_evidence(data):
    """Keep the complete canonical response, not a reconstruction from a table."""
    try:
        if len(canonical(data)) > MAX_BODY_BYTES:
            raise ValueError("Recommendation evidence is too large.")
        evidence = RankingEvidenceRequest(recommendation=data).recommendation
        if [row.rank for row in evidence.results] != list(range(1, evidence.count + 1)):
            raise ValueError("Ranks must be contiguous.")
        if len({row.asset_id for row in evidence.results}) != evidence.count:
            raise ValueError("Duplicate asset IDs.")
        return evidence.model_dump(mode="json")
    except (ValueError, TypeError, RecursionError) as exc:
        raise ValueError(
            "Invalid or oversized recorded recommendation response."
        ) from exc


def uploaded_evidence(content):
    if not 0 < len(content) <= MAX_BODY_BYTES:
        raise ValueError("Choose a nonempty recommendation JSON of at most 2 MiB.")
    try:
        data = json.loads(
            content.decode("utf-8-sig"),
            object_pairs_hook=_unique_pairs,
            parse_constant=_nonfinite,
        )
    except (ValueError, RecursionError) as exc:
        raise ValueError("Invalid recommendation JSON.") from exc
    return recorded_evidence(data)


def session_evidence(saved, backend):
    if not isinstance(saved, dict) or saved.get("backend") != backend:
        return None
    return recorded_evidence(saved.get("data"))


def configuration(client):
    try:
        return XaiConfig.model_validate(client.get("/xai/config"))
    except ValidationError as exc:
        raise ApiError("Invalid XAI configuration from backend.") from exc


def ranking_request(operation, evidence, arguments):
    _, schema = OPERATIONS[operation]
    try:
        # Preserve omitted scenario fields (notably target_scene).
        request = schema.model_validate({"recommendation": evidence, **arguments})
        payload = request.model_dump(mode="json", exclude_unset=True)
        payload["recommendation"] = evidence
        if len(json.dumps(payload, allow_nan=False).encode("utf-8")) > MAX_BODY_BYTES:
            raise ValueError("Request too large.")
        return payload
    except (ValueError, TypeError) as exc:
        raise ValueError("Invalid or oversized explanation request.") from exc


def run_ranking(client, operation, payload):
    raw = client.post(OPERATIONS[operation][0], payload)
    try:
        if not {
            "schema_version",
            "operation",
            "evidence_origin",
            "evidence_authenticated",
            "evidence_sha256",
            "result",
        }.issubset(raw):
            raise ValueError("Missing explanation provenance.")
        envelope = XaiResult.model_validate(raw)
        if (
            envelope.operation != operation
            or envelope.evidence_sha256 != fingerprint(payload["recommendation"])
            or raw["evidence_authenticated"] is not False
            or (envelope.result.get("method"), envelope.result.get("scope"))
            != METHODS[operation]
        ):
            raise ValueError("Mismatched recorded evidence.")
        return envelope.model_dump(mode="json")
    except (ValueError, TypeError) as exc:
        raise ApiError("Explanation does not match the submitted evidence.") from exc


def visual_request(**arguments):
    try:
        return VisualLimeRequest.model_validate(arguments).model_dump(mode="json")
    except ValidationError as exc:
        raise ValueError(
            "Enter a valid asset ID, model version and LIME settings."
        ) from exc


def preview_bytes(encoded, width, height):
    """Decode only bounded PNG previews; never open user- or server-provided paths."""
    if len(encoded) > ((MAX_PNG_BYTES + 2) // 3) * 4:
        raise ValueError("Preview exceeds its size limit.")
    try:
        data = base64.b64decode(encoded, validate=True)
        if not 0 < len(data) <= MAX_PNG_BYTES:
            raise ValueError("Invalid preview size.")
        with Image.open(io.BytesIO(data)) as img:
            if img.format != "PNG" or img.size != (width, height):
                raise ValueError("Preview dimensions or format mismatch.")
            img.verify()
        return data
    except (binascii.Error, OSError, Image.DecompressionBombError) as exc:
        raise ValueError("Invalid PNG preview.") from exc


def run_visual(client, payload):
    raw = client.post("/xai/visual/lime", payload, timeout=300)
    try:
        result = VisualLimeResult.model_validate(raw)
        if (
            result.asset_id != payload["asset_id"]
            or result.request.model_dump(mode="json") != payload
            or (
                payload["model_version"] is not None
                and result.model_version != payload["model_version"]
            )
            or result.model_calls != payload["samples"]
            or result.fit_count + result.heldout_count != result.model_calls
            or not 1 <= result.preview_width <= 384
            or not 1 <= result.preview_height <= 384
            or not 2 <= result.actual_regions <= 96
            or set(result.targets) != set(TARGETS)
        ):
            raise ValueError("Visual explanation contract mismatch.")
        encoded = [result.original_png_base64, result.boundaries_png_base64]
        for target in result.targets.values():
            if len(target.coefficients) != result.actual_regions:
                raise ValueError("Coefficient count mismatch.")
            encoded.append(target.overlay_png_base64)
        for value in encoded:
            preview_bytes(value, result.preview_width, result.preview_height)
        return result.model_dump(mode="json")
    except (ValueError, TypeError) as exc:
        raise ApiError(
            "Invalid or mismatched visual explanation from backend."
        ) from exc


def request_identity(backend, operation, payload):
    return fingerprint([backend, operation, payload])


def matching_result(state, operation, identity):
    saved = state.get(operation)
    return (
        saved["data"]
        if isinstance(saved, dict) and saved.get("identity") == identity
        else None
    )
