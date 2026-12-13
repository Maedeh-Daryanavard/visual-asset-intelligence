"""REST API endpoints for hybrid visual and semantic retrieval."""

from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Annotated

from fastapi import (
    APIRouter,
    File,
    Form,
    HTTPException,
    Request,
    UploadFile,
)
from pydantic import ValidationError

from visual_asset_intelligence.database.vector_store_manager import (
    VectorStoreManager,
)
from visual_asset_intelligence.ingestion.validator import (
    MAX_FILE_SIZE,
    ImageValidationError,
)
from visual_asset_intelligence.retrieval.hybrid_search import (
    HybridSearchEngine,
)
from visual_asset_intelligence.schemas.hybrid_search import (
    HybridSearchRequest,
    HybridSearchResponse,
)
from visual_asset_intelligence.schemas.metadata_filter import (
    MetadataFilter,
)
from visual_asset_intelligence.schemas.uploaded_hybrid_search import (
    UploadedHybridSearchRequest,
)

router = APIRouter(
    prefix="/retrieval",
    tags=["Hybrid Retrieval"],
)

ALLOWED_SUFFIXES = {
    ".jpg",
    ".jpeg",
    ".png",
    ".webp",
    ".bmp",
}


def get_manager(
    request: Request,
) -> VectorStoreManager:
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


def check_database_error(exc: Exception) -> None:
    """Translate database connectivity failures into HTTP errors."""

    try:
        from sqlalchemy.exc import OperationalError
    except ImportError:
        return

    if isinstance(exc, OperationalError):
        raise HTTPException(
            status_code=503,
            detail="Metadata database is unavailable.",
        ) from exc


@router.get("/hybrid-stats")
def hybrid_stats(request: Request):
    """Return hybrid retrieval system information."""

    manager = get_manager(request)

    with manager.lock:
        visual_count = manager.dinov2_store.count()
        semantic_count = manager.clip_store.count()

    return {
        "status": "available",
        "fusion_method": "weighted_rrf",
        "visual": {
            "model_name": manager.dinov2_store.model_name,
            "collection": manager.dinov2_store.collection_name,
            "embedding_dim": manager.dinov2_store.vector_size,
            "indexed_assets": visual_count,
        },
        "semantic": {
            "model_name": manager.clip_store.model_name,
            "collection": manager.clip_store.collection_name,
            "embedding_dim": manager.clip_store.vector_size,
            "indexed_assets": semantic_count,
        },
        "capabilities": {
            "indexed_image_search": True,
            "text_search": True,
            "uploaded_image_search": True,
            "metadata_filtering_supported": True,
            "weighted_rank_fusion": True,
        },
    }


@router.post(
    "/search-hybrid",
    response_model=HybridSearchResponse,
)
def search_hybrid(
    payload: HybridSearchRequest,
    request: Request,
) -> HybridSearchResponse:
    """Search using an indexed image, text, or both."""

    manager = get_manager(request)

    engine = HybridSearchEngine(manager)

    try:
        return engine.search(payload)

    except KeyError as exc:
        raise HTTPException(
            status_code=404,
            detail="Indexed query asset was not found.",
        ) from exc

    except ImportError as exc:
        raise HTTPException(
            status_code=503,
            detail="Required retrieval dependencies are unavailable.",
        ) from exc

    except OSError as exc:
        raise HTTPException(
            status_code=503,
            detail="A retrieval resource could not be loaded.",
        ) from exc

    except Exception as exc:
        check_database_error(exc)
        raise


@router.post(
    "/search-hybrid-by-image",
    response_model=HybridSearchResponse,
)
def search_hybrid_by_image(
    request: Request,
    file: Annotated[UploadFile, File()],
    query: Annotated[str | None, Form(max_length=1000)] = None,
    top_k: Annotated[int, Form(ge=1, le=100)] = 5,
    candidate_k: Annotated[int, Form(ge=1, le=100)] = 20,
    visual_weight: Annotated[float, Form(ge=0, le=1)] = 0.5,
    semantic_weight: Annotated[float, Form(ge=0, le=1)] = 0.5,
    rrf_k: Annotated[int, Form(ge=1, le=1000)] = 60,
    exclude_self: Annotated[bool, Form()] = True,
    filters: Annotated[str | None, Form(max_length=4000)] = None,
) -> HybridSearchResponse:
    """Search using an uploaded image and optional text."""

    try:
        manager = get_manager(request)

        original_filename = (file.filename or "").replace("\\", "/").rsplit("/", 1)[-1]

        suffix = Path(original_filename).suffix.lower()

        if suffix not in ALLOWED_SUFFIXES:
            raise HTTPException(
                status_code=400,
                detail="Unsupported image format.",
            )

        try:
            metadata_filters = (
                MetadataFilter.model_validate_json(filters)
                if filters is not None
                else None
            )

            payload = UploadedHybridSearchRequest(
                query=query,
                top_k=top_k,
                candidate_k=candidate_k,
                visual_weight=visual_weight,
                semantic_weight=semantic_weight,
                rrf_k=rrf_k,
                exclude_self=exclude_self,
                filters=metadata_filters,
            )

        except ValidationError as exc:
            raise HTTPException(
                status_code=422,
                detail=exc.errors(
                    include_url=False,
                    include_context=False,
                    include_input=False,
                ),
            ) from exc

        content = file.file.read(MAX_FILE_SIZE + 1)

        if len(content) > MAX_FILE_SIZE:
            raise HTTPException(
                status_code=413,
                detail="Uploaded image exceeds the size limit.",
            )

        with TemporaryDirectory() as temp_dir:
            image_path = Path(temp_dir) / f"query{suffix}"

            image_path.write_bytes(content)

            engine = HybridSearchEngine(manager)

            response = engine.search_uploaded_image(
                image_path=image_path,
                request=payload,
            )

            response.query_filename = original_filename

            return response

    except ImageValidationError as exc:
        raise HTTPException(
            status_code=400,
            detail="Invalid or corrupted image.",
        ) from exc

    except ImportError as exc:
        raise HTTPException(
            status_code=503,
            detail="Required retrieval dependencies are unavailable.",
        ) from exc

    except OSError as exc:
        raise HTTPException(
            status_code=503,
            detail="A retrieval resource could not be loaded.",
        ) from exc

    except Exception as exc:
        check_database_error(exc)
        raise

    finally:
        file.file.close()
