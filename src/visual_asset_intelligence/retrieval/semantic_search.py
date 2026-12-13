"""Semantic text-to-image retrieval engine."""

import time
from threading import RLock

from visual_asset_intelligence.database.qdrant_store import (
    CLIP_MODEL,
    QdrantVectorStore,
)
from visual_asset_intelligence.retrieval.visual_search import (
    VisualSearchEngine,
)
from visual_asset_intelligence.schemas.semantic_search import (
    TextSearchRequest,
    TextSearchResponse,
)
from visual_asset_intelligence.services.clip_runtime import (
    embed_text_query,
)


class SemanticSearchEngine:
    """Retrieve images using CLIP text embeddings."""

    def __init__(
        self,
        store: QdrantVectorStore,
        lock=None,
    ) -> None:
        self.store = store
        self.lock = lock if lock is not None else RLock()

        self.search_engine = VisualSearchEngine(
            store,
        )

    def search(
        self,
        request: TextSearchRequest,
        allowed_asset_ids: list[str] | None = None,
        exclude_asset_id: str | None = None,
    ) -> TextSearchResponse:
        """Encode a query and retrieve matching images."""

        total_start = time.perf_counter()

        encoding_start = time.perf_counter()

        vector = embed_text_query(
            request.query,
        )

        encoding_latency_ms = (time.perf_counter() - encoding_start) * 1000

        retrieval_start = time.perf_counter()

        with self.lock:
            response = self.search_engine.search_vector(
                vector=vector.tolist(),
                top_k=request.top_k,
                score_threshold=request.score_threshold,
                model_name=CLIP_MODEL,
                allowed_asset_ids=allowed_asset_ids,
                exclude_asset_id=exclude_asset_id,
            )

        retrieval_latency_ms = (time.perf_counter() - retrieval_start) * 1000

        total_latency_ms = (time.perf_counter() - total_start) * 1000

        return TextSearchResponse(
            query=request.query,
            model_name=CLIP_MODEL,
            count=len(response.results),
            results=response.results,
            encoding_latency_ms=encoding_latency_ms,
            retrieval_latency_ms=retrieval_latency_ms,
            total_latency_ms=total_latency_ms,
        )
