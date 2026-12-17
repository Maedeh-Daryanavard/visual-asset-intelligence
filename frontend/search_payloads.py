"""Build dashboard search requests using the existing backend schemas."""

import json
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from pathlib import Path

from PIL import Image, UnidentifiedImageError

from visual_asset_intelligence.schemas.hybrid_search import HybridSearchRequest
from visual_asset_intelligence.schemas.retrieval import SearchRequest
from visual_asset_intelligence.schemas.semantic_search import TextSearchRequest
from visual_asset_intelligence.schemas.uploaded_hybrid_search import (
    UploadedHybridSearchRequest,
)

MODES = (
    "Visual · uploaded image",
    "Visual · indexed image",
    "Semantic · text",
    "Hybrid · indexed image + text",
    "Hybrid · uploaded image + text",
)
MAX_UPLOAD_BYTES = 25 * 1024 * 1024
MAX_IMAGE_PIXELS = 25_000_000
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


@dataclass(frozen=True)
class SearchSpec:
    path: str
    payload: dict
    upload: bool = False


def prepare_image(filename, content):
    """Validate a local upload and return a bounded RGB preview."""
    if Path(filename).suffix.lower() not in IMAGE_EXTENSIONS:
        raise ValueError("Unsupported image format.")
    if not content or len(content) > MAX_UPLOAD_BYTES:
        raise ValueError("Select an image smaller than 25 MiB.")
    try:
        with Image.open(BytesIO(content)) as image:
            if image.width * image.height > MAX_IMAGE_PIXELS:
                raise ValueError("Image dimensions exceed 25 million pixels.")
            preview = image.convert("RGB")
            preview.thumbnail((600, 600))
            return preview
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise ValueError("Invalid or corrupted image.") from exc


def build_search_spec(
    mode,
    *,
    asset_id="",
    query="",
    top_k=5,
    candidate_k=20,
    threshold=None,
    visual_weight=0.5,
    filters=None,
):
    if mode not in MODES:
        raise ValueError("Unsupported search mode.")
    asset_id = asset_id.strip()
    query = query.strip()
    if mode == MODES[0]:
        if not 1 <= top_k <= 100 or (
            threshold is not None and not -1 <= threshold <= 1
        ):
            raise ValueError("Invalid visual search options.")
        payload = {"top_k": top_k}
        if threshold is not None:
            payload["score_threshold"] = threshold
        return SearchSpec("/retrieval/search-by-image", payload, True)
    if mode == MODES[1]:
        request = SearchRequest(
            asset_id=asset_id,
            top_k=top_k,
            score_threshold=threshold,
            exclude_self=True,
        )
        return SearchSpec("/retrieval/search", request.model_dump(exclude_none=True))
    if mode == MODES[2]:
        request = TextSearchRequest(query=query, top_k=top_k, score_threshold=threshold)
        return SearchSpec(
            "/retrieval/search-by-text", request.model_dump(exclude_none=True)
        )

    common = {
        "query": query,
        "top_k": top_k,
        "candidate_k": candidate_k,
        "visual_weight": visual_weight,
        "semantic_weight": 1.0 - visual_weight,
        "rrf_k": 60,
        "exclude_self": True,
        "filters": filters or None,
    }
    if mode == MODES[3]:
        request = HybridSearchRequest(asset_id=asset_id, **common)
        return SearchSpec(
            "/retrieval/search-hybrid", request.model_dump(exclude_none=True)
        )
    request = UploadedHybridSearchRequest(**common)
    payload = request.model_dump(exclude_none=True)
    if "filters" in payload:
        payload["filters"] = json.dumps(payload["filters"])
    return SearchSpec("/retrieval/search-hybrid-by-image", payload, True)


def query_signature(spec, content=None):
    """Identify a submitted query without retaining uploaded bytes."""
    identity = {
        "path": spec.path,
        "payload": spec.payload,
        "image_sha256": sha256(content).hexdigest() if content is not None else None,
    }
    return sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
