"""Read-only registration configuration for future generation endpoints."""

from fastapi import APIRouter, HTTPException

from visual_asset_intelligence.generation.config import GenerationSettings
from visual_asset_intelligence.generation.errors import GenerationConfigError
from visual_asset_intelligence.generation.service import GenerationService
from visual_asset_intelligence.schemas.generation import GenerationConfigResponse

router = APIRouter(prefix="/generation", tags=["Generation"])


@router.get("/config", response_model=GenerationConfigResponse)
def generation_config() -> GenerationConfigResponse:
    """Describe configured adapters without loading models or making requests."""
    try:
        settings = GenerationSettings.from_env()
    except GenerationConfigError as exc:
        raise HTTPException(
            status_code=503, detail="Generation configuration is invalid."
        ) from exc
    return GenerationService(settings).configuration()
