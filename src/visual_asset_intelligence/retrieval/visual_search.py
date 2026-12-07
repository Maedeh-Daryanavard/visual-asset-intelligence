"""Visual similarity search using Qdrant."""

from qdrant_client import models

from visual_asset_intelligence.database.qdrant_store import (
    QdrantVectorStore,
    generate_point_id,
)
from visual_asset_intelligence.schemas.retrieval import (
    SearchRequest,
    SearchResponse,
    SearchResult,
)


class VisualSearchEngine:
    """Retrieve visually similar indexed assets."""

    def __init__(
        self,
        store: QdrantVectorStore,
    ) -> None:
        self.store = store

    def search(
        self,
        request: SearchRequest,
    ) -> SearchResponse:
        """Search for assets similar to an indexed image."""

        query_vector = self.store.get_vector(request.asset_id)

        must = []
        must_not = []

        if request.model_name:
            must.append(
                models.FieldCondition(
                    key="model_name",
                    match=models.MatchValue(value=request.model_name),
                )
            )

        if request.exclude_self:
            must_not.append(
                models.HasIdCondition(has_id=[generate_point_id(request.asset_id)])
            )

        query_filter = models.Filter(
            must=must,
            must_not=must_not,
        )

        response = self.store.client.query_points(
            collection_name=self.store.collection_name,
            query=query_vector,
            query_filter=query_filter,
            limit=request.top_k,
            score_threshold=request.score_threshold,
            with_payload=True,
            with_vectors=False,
        )

        results = []

        for point in response.points:
            payload = point.payload or {}

            results.append(
                SearchResult(
                    asset_id=payload["asset_id"],
                    filename=payload["filename"],
                    model_name=payload["model_name"],
                    score=float(point.score),
                )
            )

        return SearchResponse(
            query_asset_id=request.asset_id,
            count=len(results),
            results=results,
        )
