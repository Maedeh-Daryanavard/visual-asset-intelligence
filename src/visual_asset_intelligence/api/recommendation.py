"""REST API endpoints for context-aware recommendations."""

import logging

from fastapi import APIRouter, HTTPException, Request
from sqlalchemy.exc import OperationalError

from visual_asset_intelligence.core.exceptions import (
    AssetNotFoundError,
    ProfileNotFoundError,
)
from visual_asset_intelligence.recommendation.engine import (
    RecommendationEngine,
)
from visual_asset_intelligence.schemas.recommendation import (
    RecommendationRequest,
    RecommendationResponse,
)
from visual_asset_intelligence.schemas.recommendation_system import (
    RecommendationConfigResponse,
    RecommendationStatsResponse,
)
from visual_asset_intelligence.services.recommendation_config import (
    get_recommendation_configuration,
)
from visual_asset_intelligence.services.recommendation_stats import (
    get_recommendation_statistics,
)

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/recommendation",
    tags=["Recommendation"],
)


def get_recommendation_engine(
    request: Request,
) -> RecommendationEngine:
    """Return the shared recommendation engine."""

    engine = getattr(
        request.app.state,
        "recommendation_engine",
        None,
    )

    if engine is None:
        raise HTTPException(
            status_code=503,
            detail="Recommendation engine is unavailable.",
        )

    return engine


@router.post(
    "/recommend",
    response_model=RecommendationResponse,
    summary="Generate personalized context-aware recommendations",
    description=(
        "Recommend visual assets using multimodal retrieval, "
        "stored aesthetic predictions, scene compatibility, "
        "optional user preferences, and configurable ranking weights."
    ),
    responses={
        404: {"description": "Indexed query asset orpreference profile was not found."},
        503: {"description": "Required recommendation resources are unavailable."},
        500: {"description": "Unexpected recommendation failure."},
    },
)
def recommend(
    payload: RecommendationRequest,
    request: Request,
) -> RecommendationResponse:
    """Generate ranked and explainable visual recommendations."""

    engine = get_recommendation_engine(request)

    try:
        return engine.recommend(payload)

    except ProfileNotFoundError as exc:
        raise HTTPException(
            status_code=404,
            detail="Preference profile not found.",
        ) from exc

    except AssetNotFoundError as exc:
        raise HTTPException(
            status_code=404,
            detail="Indexed query asset was not found.",
        ) from exc

    except OperationalError as exc:
        logger.warning("Recommendation metadata database is unavailable.")

        raise HTTPException(
            status_code=503,
            detail="Metadata database is unavailable.",
        ) from exc

    except ImportError as exc:
        logger.warning("Required recommendation dependencies are unavailable.")

        raise HTTPException(
            status_code=503,
            detail="Required recommendation dependencies are unavailable.",
        ) from exc

    except OSError as exc:
        logger.warning("A recommendation resource could not be loaded.")

        raise HTTPException(
            status_code=503,
            detail="A recommendation resource could not be loaded.",
        ) from exc

    except Exception as exc:
        logger.exception("Unexpected recommendation failure.")

        raise HTTPException(
            status_code=500,
            detail="An unexpected recommendation error occurred.",
        ) from exc


@router.get(
    "/stats",
    response_model=RecommendationStatsResponse,
    summary="Get recommendation system statistics",
    description=(
        "Return indexed asset counts, stored aesthetic "
        "prediction coverage, available model versions, "
        "and CLIP runtime status."
    ),
    responses={
        503: {"description": ("Required recommendation resources are unavailable.")},
        500: {"description": "Unexpected statistics failure."},
    },
)
def recommendation_stats(
    request: Request,
) -> RecommendationStatsResponse:
    """Return read-only recommendation statistics."""

    engine = get_recommendation_engine(request)

    manager = engine.hybrid_engine.manager

    try:
        return get_recommendation_statistics(manager)

    except OperationalError as exc:
        logger.warning("Recommendation statistics database is unavailable.")

        raise HTTPException(
            status_code=503,
            detail="Metadata database is unavailable.",
        ) from exc

    except OSError as exc:
        raise HTTPException(
            status_code=503,
            detail="Vector database is unavailable.",
        ) from exc

    except Exception as exc:
        logger.exception("Unexpected recommendation statistics failure.")

        raise HTTPException(
            status_code=500,
            detail="An unexpected statistics error occurred.",
        ) from exc


@router.get(
    "/config",
    response_model=RecommendationConfigResponse,
    summary="Get recommendation configuration",
    description=(
        "Return supported query modes, scenes, ranking "
        "weights, missing prediction policies, and "
        "recommendation capabilities."
    ),
)
def recommendation_config() -> RecommendationConfigResponse:
    """Return supported recommendation settings."""

    return get_recommendation_configuration()
