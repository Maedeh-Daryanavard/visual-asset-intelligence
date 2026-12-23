"""Main FastAPI application."""

import logging
import os
from contextlib import asynccontextmanager
from importlib import import_module
from importlib.metadata import version
from pathlib import Path

from fastapi import FastAPI

from visual_asset_intelligence.agent.assistant_runtime import create_assistant_service
from visual_asset_intelligence.api.assistant import router as assistant_router
from visual_asset_intelligence.api.document_rag import (
    router as document_rag_router,
)
from visual_asset_intelligence.api.generation import router as generation_router
from visual_asset_intelligence.api.monitoring import router as monitoring_router
from visual_asset_intelligence.api.visual_metadata import (
    router as visual_metadata_router,
)
from visual_asset_intelligence.api.xai import router as xai_router

APP_VERSION = version("visual-asset-intelligence")
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage shared application resources."""

    app.state.vector_store = None
    app.state.clip_store = None
    app.state.vector_store_manager = None
    app.state.recommendation_engine = None
    app.state.assistant_service = None

    manager = None

    try:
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

            logger.info("Vector retrieval dependencies are unavailable.")

        else:
            storage_override = os.getenv("VAI_VECTOR_STORAGE")

            if storage_override:
                storage_path = Path(storage_override).resolve()

                if not storage_path.is_dir():
                    raise RuntimeError(f"Vector storage does not exist: {storage_path}")

                manager = VectorStoreManager(storage_path=storage_path)
            else:
                manager = VectorStoreManager()

            app.state.vector_store_manager = manager
            app.state.vector_store = manager.dinov2_store
            app.state.clip_store = manager.clip_store

        if manager is not None:
            try:
                import_module("psycopg")

                from visual_asset_intelligence.recommendation.engine import (
                    RecommendationEngine,
                )
                from visual_asset_intelligence.retrieval.hybrid_search import (
                    HybridSearchEngine,
                )

            except ModuleNotFoundError as exc:
                if exc.name not in {
                    "sqlalchemy",
                    "psycopg",
                    "pydantic_settings",
                }:
                    raise

                logger.info("Recommendation dependencies are unavailable.")

            else:
                hybrid_engine = HybridSearchEngine(manager)

                app.state.recommendation_engine = RecommendationEngine(hybrid_engine)

                logger.info("Shared recommendation engine initialized.")

        app.state.assistant_service = create_assistant_service(manager)
        yield

    finally:
        if app.state.assistant_service is not None:
            app.state.assistant_service.close()

        app.state.assistant_service = None
        app.state.recommendation_engine = None

        if manager is not None:
            manager.close()

        app.state.vector_store_manager = None
        app.state.vector_store = None
        app.state.clip_store = None


app = FastAPI(
    title="Visual Asset Intelligence API",
    description=(
        "An explainable and context-aware platform for visual asset intelligence."
    ),
    version=APP_VERSION,
    lifespan=lifespan,
)

app.include_router(generation_router)
app.include_router(document_rag_router)
app.include_router(assistant_router)
app.include_router(visual_metadata_router)
app.include_router(xai_router)
app.include_router(monitoring_router)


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
        "sqlalchemy",
        "psycopg",
        "pydantic_settings",
    }:
        raise

    logger.info("Optional hybrid retrieval API dependencies unavailable.")

else:
    app.include_router(hybrid_router)


try:
    import_module("psycopg")

    from visual_asset_intelligence.api.recommendation import (
        router as recommendation_router,
    )

except ModuleNotFoundError as exc:
    if exc.name not in {
        "numpy",
        "qdrant_client",
        "sqlalchemy",
        "psycopg",
        "pydantic_settings",
    }:
        raise

    logger.info("Optional recommendation API dependencies unavailable.")

else:
    app.include_router(recommendation_router)

try:
    import_module("psycopg")

    from visual_asset_intelligence.api.profiles import (
        router as profiles_router,
    )

except ModuleNotFoundError as exc:
    if exc.name not in {
        "sqlalchemy",
        "psycopg",
        "pydantic_settings",
    }:
        raise

    logger.info("Preference profile API is unavailable.")

else:
    app.include_router(profiles_router)

try:
    import_module("psycopg")

    from visual_asset_intelligence.api.assets import router as assets_router

except ModuleNotFoundError as exc:
    if exc.name not in {
        "sqlalchemy",
        "psycopg",
        "pydantic_settings",
    }:
        raise

    logger.info("Asset explorer API is unavailable.")

else:
    app.include_router(assets_router)
