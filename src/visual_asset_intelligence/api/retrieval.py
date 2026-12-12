"""API endpoints for visual retrieval."""

from contextlib import nullcontext
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Annotated

from fastapi import (
    APIRouter,
    File,
    Form,
    HTTPException,
    Request,
    Response,
    UploadFile,
)

from visual_asset_intelligence.ingestion.validator import (
    MAX_FILE_SIZE,
    SUPPORTED_EXTENSIONS,
    ImageValidationError,
)
from visual_asset_intelligence.preprocessing.image import load_rgb_image
from visual_asset_intelligence.retrieval.visual_search import (
    VisualSearchEngine,
)
from visual_asset_intelligence.schemas.retrieval import (
    SearchRequest,
    SearchResponse,
)
from visual_asset_intelligence.services.embedding_service import (
    embed_query_image,
)

router = APIRouter(
    prefix="/retrieval",
    tags=["Visual Retrieval"],
)


def get_store_lock(request: Request):
    """Return the shared database lock when available."""

    manager = getattr(
        request.app.state,
        "vector_store_manager",
        None,
    )

    if manager is None:
        return nullcontext()

    return manager.lock


@router.get("/stats")
def retrieval_stats(
    request: Request,
) -> dict[str, str | int]:
    """Return vector database statistics."""

    store = getattr(
        request.app.state,
        "vector_store",
        None,
    )

    if store is None:
        raise HTTPException(
            status_code=503,
            detail="Vector database is unavailable.",
        )

    # Shared Qdrant lock (1)
    with get_store_lock(request):
        indexed_assets = store.count()

    return {
        "collection": store.collection_name,
        "indexed_assets": indexed_assets,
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

    store = getattr(
        request.app.state,
        "vector_store",
        None,
    )

    if store is None:
        raise HTTPException(
            status_code=503,
            detail="Vector database is unavailable.",
        )

    engine = VisualSearchEngine(store)

    try:
        # Shared Qdrant lock (2)
        with get_store_lock(request):
            return engine.search(query)

    except KeyError as exc:
        raise HTTPException(
            status_code=404,
            detail="Query asset not found.",
        ) from exc


@router.post(
    "/search-by-image",
    response_model=SearchResponse,
)
def search_by_image(
    request: Request,
    file: Annotated[UploadFile, File()],
    top_k: Annotated[int, Form(ge=1, le=100)] = 5,
    score_threshold: Annotated[
        float | None,
        Form(ge=-1.0, le=1.0),
    ] = None,
) -> SearchResponse:
    """Search using a newly uploaded query image."""

    store = getattr(
        request.app.state,
        "vector_store",
        None,
    )

    if store is None:
        raise HTTPException(
            status_code=503,
            detail="Vector database is unavailable.",
        )

    suffix = Path(file.filename or "").suffix.lower()

    if suffix not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail="Unsupported image extension.",
        )

    content = file.file.read(MAX_FILE_SIZE + 1)

    if len(content) > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=413,
            detail="Image exceeds maximum file size.",
        )

    try:
        with TemporaryDirectory() as directory:
            image_path = Path(directory) / f"query{suffix}"

            image_path.write_bytes(content)

            image = load_rgb_image(image_path)

            try:
                vector = embed_query_image(image)
            finally:
                image.close()

    except ImageValidationError as exc:
        raise HTTPException(
            status_code=400,
            detail="Invalid or corrupted image.",
        ) from exc

    except ImportError as exc:
        raise HTTPException(
            status_code=503,
            detail="Vision dependencies are unavailable.",
        ) from exc

    engine = VisualSearchEngine(store)

    # Shared Qdrant lock (3)
    with get_store_lock(request):
        return engine.search_vector(
            vector=vector.tolist(),
            top_k=top_k,
            score_threshold=score_threshold,
            model_name="facebook/dinov2-small",
        )


@router.get("/thumbnail/{asset_id}")
def get_thumbnail(
    asset_id: str,
    request: Request,
) -> Response:
    """Return a thumbnail for an indexed asset."""

    store = getattr(
        request.app.state,
        "vector_store",
        None,
    )

    if store is None:
        raise HTTPException(
            status_code=503,
            detail="Vector database is unavailable.",
        )

    try:
        # Shared Qdrant lock (4)
        with get_store_lock(request):
            payload = store.get_payload(asset_id)

        image_path = Path(payload["file_path"]).resolve()

    except KeyError as exc:
        raise HTTPException(
            status_code=404,
            detail="Asset not found.",
        ) from exc

    allowed_root = Path("data/raw/images").resolve()

    if not image_path.is_relative_to(allowed_root):
        raise HTTPException(
            status_code=403,
            detail="Image access is not allowed.",
        )

    try:
        image = load_rgb_image(image_path)

        try:
            image.thumbnail((400, 400))

            buffer = BytesIO()

            image.save(
                buffer,
                format="JPEG",
                quality=85,
            )

        finally:
            image.close()

    except (ImageValidationError, OSError) as exc:
        raise HTTPException(
            status_code=404,
            detail="Image is unavailable.",
        ) from exc

    return Response(
        content=buffer.getvalue(),
        media_type="image/jpeg",
    )
