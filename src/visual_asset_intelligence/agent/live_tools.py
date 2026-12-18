"""Bound real retrieval and catalog evidence to the static agent tool schemas."""

import math
import re
from collections.abc import Callable
from typing import Protocol

from visual_asset_intelligence.agent.tool_registry import ToolRegistry
from visual_asset_intelligence.core.exceptions import AssetNotFoundError
from visual_asset_intelligence.schemas.aesthetics import AestheticPrediction
from visual_asset_intelligence.schemas.agent_tools import (
    AssetArgs,
    ImageSearchArgs,
    RecommendImagesArgs,
    VisualMetadataArgs,
    VisualSimilarityArgs,
)
from visual_asset_intelligence.schemas.asset_browser import AssetSummary
from visual_asset_intelligence.schemas.catalog_query import (
    AESTHETIC_OPERATIONS,
    CatalogQuery,
    CatalogQueryResult,
)
from visual_asset_intelligence.schemas.hybrid_search import HybridSearchRequest
from visual_asset_intelligence.schemas.recommendation import (
    RecommendationRequest,
    RecommendationResponse,
)
from visual_asset_intelligence.schemas.retrieval import SearchRequest, SearchResponse
from visual_asset_intelligence.schemas.semantic_search import (
    TextSearchRequest,
    TextSearchResponse,
)
from visual_asset_intelligence.schemas.visual_metadata_api import VisualMetadataSummary

CLIP_MODEL = "openai/clip-vit-base-patch32"
DINO_MODEL = "facebook/dinov2-small"
AESTHETIC_MODEL = "scene-aware-vit"
CANDIDATE_K = 30
MAX_CAPTION_CHARS = 512


class CatalogReader(Protocol):
    def asset_details(self, asset_id: str) -> AssetSummary | None: ...

    def aesthetic_result(
        self, asset_id: str, model_version: str
    ) -> AestheticPrediction | None: ...

    def visual_metadata(
        self, asset_id: str, limit: int
    ) -> list[VisualMetadataSummary]: ...


def _validate_id(asset_id: str) -> None:
    if re.fullmatch(r"[a-f0-9]{64}", asset_id) is None:
        raise ValueError("Invalid evidence identity.")


def _filename(value: str) -> str:
    if not value or len(value) > 512 or any(char in value for char in "/\\\x00"):
        raise ValueError("Evidence filename is not a public basename.")
    return value


def _check_rows(rows, count, limit, *, excluded=None):
    if count != len(rows) or not 0 <= count <= limit:
        raise ValueError("Evidence count is inconsistent.")
    identifiers = [row.asset_id for row in rows]
    for asset_id in identifiers:
        _validate_id(asset_id)
    if len(set(identifiers)) != len(identifiers) or excluded in identifiers:
        raise ValueError("Evidence contains unexpected asset identifiers.")


def _search_results(response, limit, model, *, excluded=None):
    _check_rows(response.results, response.count, limit, excluded=excluded)
    result = []
    for row in response.results:
        if row.model_name != model or not math.isfinite(row.score):
            raise ValueError("Unexpected retrieval evidence.")
        result.append(
            {
                "asset_id": row.asset_id,
                "filename": _filename(row.filename),
                "model_name": row.model_name,
                "similarity_score": row.score,
            }
        )
    return result


def _empty(source, asset_id, *, status="not_found"):
    return {"status": status, "source": source, "asset_id": asset_id}


def build_tool_registry(
    *,
    catalog: CatalogReader,
    semantic_search: Callable[[TextSearchRequest], TextSearchResponse],
    visual_search: Callable[[SearchRequest], SearchResponse],
    recommend: Callable[[RecommendationRequest], RecommendationResponse],
    aesthetic_model_version: str,
    query_catalog: Callable[[CatalogQuery], CatalogQueryResult] | None = None,
) -> ToolRegistry:
    """Bind trusted application services, not arbitrary model-chosen callbacks.

    This composition assumes a single authorized catalog. Authorization for
    multiple users or tenants must be enforced separately before dispatch.
    """
    if not aesthetic_model_version.strip() or len(aesthetic_model_version) > 255:
        raise ValueError("A trusted aesthetic model version is required.")

    def image_search(args: ImageSearchArgs):
        result = semantic_search(TextSearchRequest(query=args.query, top_k=args.top_k))
        if result.query != args.query or result.model_name != CLIP_MODEL:
            raise ValueError("Unexpected semantic search response.")
        return {
            "status": "ok",
            "source": "clip_semantic_retrieval",
            "query": args.query,
            "model_name": CLIP_MODEL,
            "count": result.count,
            "results": _search_results(result, args.top_k, CLIP_MODEL),
        }

    def visual_similarity(args: VisualSimilarityArgs):
        try:
            result = visual_search(
                SearchRequest(
                    asset_id=args.asset_id,
                    top_k=args.top_k,
                    exclude_self=True,
                    model_name=DINO_MODEL,
                )
            )
        except AssetNotFoundError:
            return _empty("dinov2_visual_retrieval", args.asset_id)
        if result.query_asset_id != args.asset_id:
            raise ValueError("Unexpected visual query identity.")
        return {
            "status": "ok",
            "source": "dinov2_visual_retrieval",
            "asset_id": args.asset_id,
            "model_name": DINO_MODEL,
            "count": result.count,
            "results": _search_results(
                result, args.top_k, DINO_MODEL, excluded=args.asset_id
            ),
        }

    def asset_details(args: AssetArgs):
        asset = catalog.asset_details(args.asset_id)
        if asset is None:
            return _empty("postgresql_asset_catalog", args.asset_id)
        if asset.asset_id != args.asset_id:
            raise ValueError("Unexpected catalog identity.")
        _filename(asset.filename)
        data = asset.model_dump(mode="json", include=set(AssetSummary.model_fields))
        return {"status": "ok", "source": "postgresql_asset_catalog", "asset": data}

    def aesthetic_results(args: AssetArgs):
        if catalog.asset_details(args.asset_id) is None:
            return _empty("stored_iaqa_prediction", args.asset_id)
        prediction = catalog.aesthetic_result(args.asset_id, aesthetic_model_version)
        if prediction is None:
            return _empty("stored_iaqa_prediction", args.asset_id, status="no_evidence")
        if (
            prediction.asset_id != args.asset_id
            or prediction.model_name != AESTHETIC_MODEL
            or prediction.model_version != aesthetic_model_version
        ):
            raise ValueError("Unexpected aesthetic prediction identity.")
        return {
            "status": "ok",
            "source": "stored_iaqa_prediction",
            "evidence_kind": "model_prediction",
            "prediction": prediction.model_dump(
                mode="json", include=set(AestheticPrediction.model_fields)
            ),
        }

    def visual_metadata(args: VisualMetadataArgs):
        if catalog.asset_details(args.asset_id) is None:
            return _empty("stored_vlm_metadata", args.asset_id)
        rows = catalog.visual_metadata(args.asset_id, args.limit)
        if len(rows) > args.limit:
            raise ValueError("Too many stored visual observations.")
        result = []
        seen = set()
        for row in rows:
            if (
                row.asset_id != args.asset_id
                or row.review_status not in ("approved", "unreviewed")
                or row.prediction_id in seen
            ):
                raise ValueError("Unexpected visual evidence identity or status.")
            seen.add(row.prediction_id)
            _filename(row.filename)
            data = row.model_dump(
                mode="json", include=set(VisualMetadataSummary.model_fields)
            )
            data["caption"] = row.caption[:MAX_CAPTION_CHARS]
            data["caption_projection_truncated"] = len(row.caption) > MAX_CAPTION_CHARS
            result.append(data)
        return {
            "status": "ok" if result else "no_evidence",
            "source": "stored_vlm_metadata",
            "asset_id": args.asset_id,
            "count": len(result),
            "results": result,
        }

    def recommend_images(args: RecommendImagesArgs):
        result = recommend(
            RecommendationRequest(
                retrieval=HybridSearchRequest(
                    query=args.query,
                    visual_weight=0.0,
                    semantic_weight=1.0,
                    top_k=CANDIDATE_K,
                    candidate_k=CANDIDATE_K,
                ),
                top_k=args.top_k,
                target_scene=args.target_scene,
                aesthetic_model_name=AESTHETIC_MODEL,
                aesthetic_model_version=aesthetic_model_version,
                missing_prediction_policy="retrieval_only",
            )
        )
        _check_rows(result.results, result.count, args.top_k)
        if (
            result.query != args.query
            or result.aesthetic_model_name != AESTHETIC_MODEL
            or result.aesthetic_model_version != aesthetic_model_version
            or result.target_scene != args.target_scene
            or result.personalization_active
            or result.candidate_count > CANDIDATE_K
        ):
            raise ValueError("Unexpected recommendation response.")
        rows = []
        for rank, row in enumerate(result.results, 1):
            if row.rank != rank:
                raise ValueError("Invalid ranking order.")
            prediction_available = row.aesthetic_prediction_available
            rows.append(
                {
                    "asset_id": row.asset_id,
                    "filename": _filename(row.filename),
                    "rank": row.rank,
                    "retrieval_rank": row.retrieval_rank,
                    "recommendation_score": row.recommendation_score,
                    "overall_aesthetic_score": row.overall_aesthetic_score,
                    "scene_label": row.scene_label,
                    "scene_confidence": row.scene_confidence,
                    "aesthetic_prediction_available": prediction_available,
                    "aesthetic_model_name": row.aesthetic_model_name,
                    "aesthetic_model_version": row.aesthetic_model_version,
                    "components": row.components.model_dump(mode="json"),
                    "contributions": row.contributions.model_dump(mode="json"),
                }
            )
        return {
            "status": "ok",
            "source": "context_aware_recommendation",
            "query": args.query,
            "target_scene": args.target_scene,
            "aesthetic_model_name": result.aesthetic_model_name,
            "aesthetic_model_version": result.aesthetic_model_version,
            "candidate_count": result.candidate_count,
            "candidates_with_predictions": result.candidates_with_predictions,
            "personalization_active": result.personalization_active,
            "count": result.count,
            "results": rows,
        }

    def catalog_query(args: CatalogQuery):
        if query_catalog is None:
            raise ValueError("Catalog query handler is not configured.")
        result = query_catalog(args)
        if not isinstance(result, CatalogQueryResult):
            raise ValueError("Expected validated catalog query evidence.")
        result = CatalogQueryResult.model_validate(result.model_dump(), strict=True)
        if result.query != args:
            raise ValueError("Unexpected catalog query identity.")
        if args.operation in AESTHETIC_OPERATIONS:
            if (
                result.model_name != AESTHETIC_MODEL
                or result.model_version != aesthetic_model_version
            ):
                raise ValueError("Unexpected catalog model provenance.")
        elif result.model_name is not None or result.model_version is not None:
            raise ValueError("Unexpected model provenance for catalog counts.")
        return {"status": "ok", **result.model_dump(mode="json")}

    handlers = {
        "image_search": image_search,
        "visual_similarity": visual_similarity,
        "asset_details": asset_details,
        "aesthetic_results": aesthetic_results,
        "visual_metadata": visual_metadata,
        "recommend_images": recommend_images,
    }
    if query_catalog is not None:
        handlers["catalog_query"] = catalog_query
    return ToolRegistry(handlers)
