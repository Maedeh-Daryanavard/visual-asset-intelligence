"""Main FastAPI application."""

import logging
from contextlib import asynccontextmanager
from importlib.metadata import version

from fastapi import FastAPI

APP_VERSION = version("visual-asset-intelligence")
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage optional vector database resources."""

    app.state.vector_store = None

    try:
        from visual_asset_intelligence.database.qdrant_store import (
            QdrantVectorStore,
        )
    except ImportError:
        logger.info("Optional retrieval dependencies are unavailable.")
    else:
        app.state.vector_store = QdrantVectorStore()

    try:
        yield

    finally:
        if app.state.vector_store is not None:
            app.state.vector_store.close()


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

# from importlib.metadata import version

# from fastapi import FastAPI

# APP_VERSION = version("visual-asset-intelligence")

# app = FastAPI(
#     title="Visual Asset Intelligence API",
#     description=(
#         "An explainable and context-aware platform for visual asset intelligence."
#     ),
#     version=APP_VERSION,
# )


# @app.get("/")
# def root() -> dict[str, str]:
#     """Return basic application information."""
#     return {
#         "project": "Visual Asset Intelligence",
#         "version": APP_VERSION,
#         "message": "API is running",
#     }


# @app.get("/health")
# def health_check() -> dict[str, str]:
#     """Check whether the API process is healthy."""
#     return {
#         "status": "healthy",
#         "service": "visual-asset-intelligence",
#     }
