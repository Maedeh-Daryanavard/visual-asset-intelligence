"""Hybrid retrieval for indexed and uploaded query images."""

import time
from pathlib import Path

from visual_asset_intelligence.database.qdrant_store import (
    DEFAULT_MODEL,
)
from visual_asset_intelligence.database.repositories.metadata_filter_repository import (
    MetadataFilterRepository,
)
from visual_asset_intelligence.database.vector_store_manager import (
    VectorStoreManager,
)
from visual_asset_intelligence.ingestion.hashing import (
    calculate_sha256,
)
from visual_asset_intelligence.ingestion.validator import (
    validate_image,
)
from visual_asset_intelligence.retrieval.rank_fusion import (
    normalize_weights,
    weighted_reciprocal_rank_fusion,
)
from visual_asset_intelligence.retrieval.semantic_search import (
    SemanticSearchEngine,
)
from visual_asset_intelligence.retrieval.visual_search import (
    VisualSearchEngine,
)
from visual_asset_intelligence.schemas.hybrid_search import (
    HybridSearchRequest,
    HybridSearchResponse,
)
from visual_asset_intelligence.schemas.metadata_filter import (
    MetadataFilter,
)
from visual_asset_intelligence.schemas.retrieval import (
    SearchResult,
)
from visual_asset_intelligence.schemas.semantic_search import (
    TextSearchRequest,
)
from visual_asset_intelligence.schemas.uploaded_hybrid_search import (
    UploadedHybridSearchRequest,
)


class HybridSearchEngine:
    """Combine visual, semantic, and structured retrieval."""

    def __init__(
        self,
        manager: VectorStoreManager,
    ) -> None:

        self.manager = manager

        self.visual_engine = VisualSearchEngine(
            manager.dinov2_store,
        )

        self.semantic_engine = SemanticSearchEngine(
            store=manager.clip_store,
            lock=manager.lock,
        )

    def _resolve_metadata_filters(
        self,
        filters: MetadataFilter | None,
    ) -> tuple[list[str] | None, float]:
        """Resolve structured constraints through PostgreSQL."""

        if filters is None or not filters.is_active():
            return None, 0.0

        start = time.perf_counter()

        from visual_asset_intelligence.database.session import (
            create_session,
        )

        with create_session() as session:
            repository = MetadataFilterRepository(
                session,
            )

            asset_ids = repository.find_asset_ids(
                filters,
            )

        latency_ms = (time.perf_counter() - start) * 1000

        return asset_ids, latency_ms

    def search(
        self,
        request: HybridSearchRequest,
    ) -> HybridSearchResponse:
        """Search using an indexed image or a text query."""

        return self._execute_search(
            request=request,
        )

    def search_uploaded_image(
        self,
        image_path: str | Path,
        request: UploadedHybridSearchRequest,
    ) -> HybridSearchResponse:
        """Search using an external image without indexing it."""

        total_start = time.perf_counter()

        path = validate_image(image_path)

        asset_id = calculate_sha256(path)

        indexed_request = HybridSearchRequest(
            asset_id=asset_id,
            query=request.query,
            top_k=request.top_k,
            candidate_k=request.candidate_k,
            visual_weight=request.visual_weight,
            semantic_weight=request.semantic_weight,
            rrf_k=request.rrf_k,
            exclude_self=request.exclude_self,
            filters=request.filters,
        )

        return self._execute_search(
            request=indexed_request,
            uploaded_image_path=path,
            total_start=total_start,
        )

    def _execute_search(
        self,
        request: HybridSearchRequest,
        uploaded_image_path: Path | None = None,
        total_start: float | None = None,
    ) -> HybridSearchResponse:
        """Shared retrieval pipeline."""

        if total_start is None:
            total_start = time.perf_counter()

        visual_results: list[SearchResult] = []
        semantic_results: list[SearchResult] = []

        visual_latency_ms = 0.0
        semantic_latency_ms = 0.0
        image_encoding_latency_ms = 0.0

        visual_weight = request.visual_weight if request.asset_id is not None else 0.0

        semantic_weight = request.semantic_weight if request.query is not None else 0.0

        visual_weight, semantic_weight = normalize_weights(
            visual_weight,
            semantic_weight,
        )

        # Identify the source of the query.
        if uploaded_image_path is not None:
            query_source = "uploaded"
            query_filename = uploaded_image_path.name

        elif request.asset_id is not None:
            query_source = "indexed"
            query_filename = None

        else:
            query_source = "text"
            query_filename = None

        # Validate indexed visual queries consistently.
        indexed_vector = None

        if (
            uploaded_image_path is None
            and request.asset_id is not None
            and visual_weight > 0
        ):
            with self.manager.lock:
                indexed_vector = self.manager.dinov2_store.get_vector(
                    request.asset_id,
                )

        # Resolve metadata constraints before model inference.
        allowed_asset_ids, filter_latency_ms = self._resolve_metadata_filters(
            request.filters,
        )

        eligible_assets = (
            len(allowed_asset_ids) if allowed_asset_ids is not None else None
        )

        exclude_asset_id = request.asset_id if request.exclude_self else None

        has_candidates = allowed_asset_ids is None or bool(allowed_asset_ids)

        # Visual retrieval.
        if has_candidates and request.asset_id is not None and visual_weight > 0:
            visual_start = time.perf_counter()

            if uploaded_image_path is not None:
                from visual_asset_intelligence.preprocessing.image import (
                    load_rgb_image,
                )
                from visual_asset_intelligence.services.embedding_service import (
                    embed_query_image,
                )

                encoding_start = time.perf_counter()

                image = load_rgb_image(
                    uploaded_image_path,
                )

                try:
                    vector = embed_query_image(
                        image,
                    ).tolist()

                finally:
                    image.close()

                image_encoding_latency_ms = (
                    time.perf_counter() - encoding_start
                ) * 1000

            else:
                vector = indexed_vector

            if vector is None:
                raise RuntimeError("Visual query vector is unavailable.")

            with self.manager.lock:
                visual_response = self.visual_engine.search_vector(
                    vector=vector,
                    top_k=request.candidate_k,
                    model_name=DEFAULT_MODEL,
                    exclude_asset_id=exclude_asset_id,
                    allowed_asset_ids=allowed_asset_ids,
                )

            visual_results = visual_response.results

            visual_latency_ms = (time.perf_counter() - visual_start) * 1000

        # Semantic retrieval.
        if has_candidates and request.query is not None and semantic_weight > 0:
            semantic_start = time.perf_counter()

            semantic_request = TextSearchRequest(
                query=request.query,
                top_k=request.candidate_k,
            )

            semantic_response = self.semantic_engine.search(
                semantic_request,
                allowed_asset_ids=allowed_asset_ids,
                exclude_asset_id=exclude_asset_id,
            )

            semantic_results = semantic_response.results

            semantic_latency_ms = (time.perf_counter() - semantic_start) * 1000

        # Weighted Reciprocal Rank Fusion.
        fusion_start = time.perf_counter()

        fused_results = weighted_reciprocal_rank_fusion(
            visual_results=visual_results,
            semantic_results=semantic_results,
            visual_weight=visual_weight,
            semantic_weight=semantic_weight,
            rrf_k=request.rrf_k,
        )

        fusion_latency_ms = (time.perf_counter() - fusion_start) * 1000

        final_results = fused_results[: request.top_k]

        total_latency_ms = (time.perf_counter() - total_start) * 1000

        return HybridSearchResponse(
            query_asset_id=request.asset_id,
            query=request.query,
            query_source=query_source,
            query_filename=query_filename,
            visual_weight=visual_weight,
            semantic_weight=semantic_weight,
            rrf_k=request.rrf_k,
            filters=request.filters,
            eligible_assets=eligible_assets,
            visual_candidates=len(visual_results),
            semantic_candidates=len(semantic_results),
            unique_candidates=len(fused_results),
            count=len(final_results),
            results=final_results,
            filter_latency_ms=filter_latency_ms,
            image_encoding_latency_ms=image_encoding_latency_ms,
            visual_latency_ms=visual_latency_ms,
            semantic_latency_ms=semantic_latency_ms,
            fusion_latency_ms=fusion_latency_ms,
            total_latency_ms=total_latency_ms,
        )
