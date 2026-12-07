"""API endpoints for visual retrieval."""

from fastapi import APIRouter, HTTPException, Request

from visual_asset_intelligence.retrieval.visual_search import (
    VisualSearchEngine,
)
from visual_asset_intelligence.schemas.retrieval import (
    SearchRequest,
    SearchResponse,
)

router = APIRouter(
    prefix="/retrieval",
    tags=["Visual Retrieval"],
)


@router.get("/stats")
def retrieval_stats(
    request: Request,
) -> dict[str, str | int]:
    """Return vector database statistics."""

    store = request.app.state.vector_store

    if store is None:
        raise HTTPException(
            status_code=503,
            detail="Vector database is unavailable.",
        )

    return {
        "collection": store.collection_name,
        "indexed_assets": store.count(),
        "embedding_dim": store.vector_size,
    }


@router.post(
    "/search",
    response_model=SearchResponse,
)
def search_images(
    query: SearchRequest,
    request: Request,
) -> SearchResponse:
    """Retrieve visually similar indexed images."""

    store = request.app.state.vector_store

    if store is None:
        raise HTTPException(
            status_code=503,
            detail="Vector database is unavailable.",
        )

    engine = VisualSearchEngine(store)

    try:
        return engine.search(query)

    except KeyError as exc:
        raise HTTPException(
            status_code=404,
            detail="Query asset not found.",
        ) from exc
