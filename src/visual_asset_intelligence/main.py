"""Main FastAPI application."""

import logging
from contextlib import asynccontextmanager
from importlib.metadata import version

from fastapi import FastAPI

APP_VERSION = version("visual-asset-intelligence")
logger = logging.getLogger(__name__)


# @asynccontextmanager
# async def lifespan(app: FastAPI):
#     """Manage optional vector database resources."""

#     app.state.vector_store = None

#     try:
#         from visual_asset_intelligence.database.qdrant_store import (
#             QdrantVectorStore,
#         )
#     except ImportError:
#         logger.info("Optional retrieval dependencies are unavailable.")
#     else:
#         app.state.vector_store = QdrantVectorStore()

#     try:
#         yield


#     finally:
#         if app.state.vector_store is not None:
#             app.state.vector_store.close()
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage application resources."""

    app.state.vector_store = None
    app.state.clip_store = None
    app.state.vector_store_manager = None

    try:
        from visual_asset_intelligence.database.vector_store_manager import (
            VectorStoreManager,
        )

    except ModuleNotFoundError as exc:
        if exc.name not in {
            "qdrant_client",
            "numpy",
        }:
            raise

        logging.getLogger(__name__).info(
            "Vector retrieval dependencies are unavailable."
        )

    else:
        manager = VectorStoreManager()

        app.state.vector_store_manager = manager
        app.state.vector_store = manager.dinov2_store
        app.state.clip_store = manager.clip_store

    try:
        yield

    finally:
        manager = app.state.vector_store_manager

        if manager is not None:
            manager.close()


app = FastAPI(
    title="Visual Asset Intelligence API",
    description=(
        "An explainable and context-aware platform for visual asset intelligence."
    ),
    version=APP_VERSION,
    lifespan=lifespan,
)


@app.get("/")
def root() -> dict[str, str]:
    """Return basic application information."""

    return {
        "project": "Visual Asset Intelligence",
        "version": APP_VERSION,
        "message": "API is running",
    }


@app.get("/health")
def health_check() -> dict[str, str]:
    """Check whether the API process is healthy."""

    return {
        "status": "healthy",
        "service": "visual-asset-intelligence",
    }


try:
    from visual_asset_intelligence.api.retrieval import router
except ImportError:
    logger.info("Retrieval API is not installed.")
else:
    app.include_router(router)

try:
    from visual_asset_intelligence.api.aesthetics import (
        router as aesthetics_router,
    )
except ModuleNotFoundError as exc:
    if exc.name not in {
        "sqlalchemy",
        "psycopg",
        "pydantic_settings",
        "python_multipart",
        "multipart",
    }:
        raise

    logging.getLogger(__name__).info("Optional aesthetic API dependencies unavailable.")
else:
    app.include_router(aesthetics_router)


try:
    from visual_asset_intelligence.api.semantic_retrieval import (
        router as semantic_retrieval_router,
    )

except ModuleNotFoundError as exc:
    if exc.name not in {
        "numpy",
        "qdrant_client",
    }:
        raise

    logging.getLogger(__name__).info("Semantic retrieval API is unavailable.")

else:
    app.include_router(
        semantic_retrieval_router,
    )
try:
    from visual_asset_intelligence.api.hybrid_retrieval import (
        router as hybrid_router,
    )

except ModuleNotFoundError as exc:
    if exc.name not in {
        "numpy",
        "qdrant_client",
    }:
        raise

else:
    app.include_router(hybrid_router)
