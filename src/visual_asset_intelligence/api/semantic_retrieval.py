"""API endpoints for semantic image retrieval."""

from fastapi import APIRouter, HTTPException, Request

from visual_asset_intelligence.database.qdrant_store import (
    CLIP_COLLECTION,
    CLIP_EMBEDDING_DIM,
    CLIP_MODEL,
)
from visual_asset_intelligence.retrieval.semantic_search import (
    SemanticSearchEngine,
)
from visual_asset_intelligence.schemas.semantic_search import (
    TextSearchRequest,
    TextSearchResponse,
)
from visual_asset_intelligence.services.clip_runtime import (
    is_clip_loaded,
)

router = APIRouter(
    prefix="/retrieval",
    tags=["Semantic Retrieval"],
)


def get_manager(request: Request):
    """Return the shared vector store manager."""

    manager = getattr(
        request.app.state,
        "vector_store_manager",
        None,
    )

    if manager is None:
        raise HTTPException(
            status_code=503,
            detail="Vector database is unavailable.",
        )

    return manager


@router.get("/semantic-stats")
def semantic_stats(request: Request):
    """Return CLIP collection and runtime statistics."""

    manager = get_manager(request)

    with manager.lock:
        indexed_assets = manager.clip_store.count()

    return {
        "model_name": CLIP_MODEL,
        "collection": CLIP_COLLECTION,
        "embedding_dim": CLIP_EMBEDDING_DIM,
        "indexed_assets": indexed_assets,
        "model_loaded": is_clip_loaded(),
    }


@router.post(
    "/search-by-text",
    response_model=TextSearchResponse,
)
def search_by_text(
    payload: TextSearchRequest,
    request: Request,
) -> TextSearchResponse:
    """Retrieve images using a natural-language query."""

    manager = get_manager(request)

    engine = SemanticSearchEngine(
        store=manager.clip_store,
        lock=manager.lock,
    )

    try:
        return engine.search(payload)

    except ImportError as exc:
        raise HTTPException(
            status_code=503,
            detail="CLIP dependencies are unavailable.",
        ) from exc

    except OSError as exc:
        raise HTTPException(
            status_code=503,
            detail="CLIP model resources are unavailable.",
        ) from exc
