"""Expose stored VLM evidence without running inference or making database writes."""

import logging
from collections.abc import Iterator
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Path, Query
from pydantic import ValidationError

from visual_asset_intelligence.schemas.visual_metadata_api import (
    ReviewStatus,
    VisualMetadataDetail,
    VisualMetadataPage,
)
from visual_asset_intelligence.services.visual_metadata_query import (
    StoredEvidenceError,
    VisualMetadataReader,
)

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/visual-metadata", tags=["Generated Visual Metadata"])


def get_metadata_reader() -> Iterator[VisualMetadataReader]:
    """Load optional database dependencies only when a read is requested."""
    try:
        from sqlalchemy.exc import SQLAlchemyError

        from visual_asset_intelligence.database.repositories.visual_metadata_reader import (  # noqa: E501
            PostgresVisualMetadataReader,
        )
        from visual_asset_intelligence.database.session import create_session
    except ModuleNotFoundError as exc:
        if exc.name not in {"sqlalchemy", "psycopg", "pydantic_settings"}:
            raise
        raise HTTPException(
            503, detail="Visual metadata database is unavailable."
        ) from exc
    try:
        with create_session() as session:
            yield PostgresVisualMetadataReader(session)
    except (SQLAlchemyError, StoredEvidenceError, ValidationError) as exc:
        logger.warning("Visual metadata lookup unavailable.")
        raise HTTPException(
            503, detail="Visual metadata database is unavailable."
        ) from exc
    except ModuleNotFoundError as exc:
        # The driver may only be imported when the SQLAlchemy engine is created.
        if exc.name != "psycopg":
            raise
        raise HTTPException(
            503, detail="Visual metadata database is unavailable."
        ) from exc


Reader = Annotated[VisualMetadataReader, Depends(get_metadata_reader)]
Limit = Annotated[int, Query(ge=1, le=100)]
Offset = Annotated[int, Query(ge=0)]
ModelFilter = Annotated[str | None, Query(min_length=1, max_length=255)]
AssetPath = Annotated[str, Path(pattern=r"^[a-f0-9]{64}$")]
PredictionPath = Annotated[int, Path(gt=0)]


@router.get("", response_model=VisualMetadataPage)
def list_visual_metadata(
    reader: Reader,
    limit: Limit = 20,
    offset: Offset = 0,
    model_name: ModelFilter = None,
    review_status: ReviewStatus | None = None,
) -> VisualMetadataPage:
    """Return versioned generated observations with optional exact filters."""
    return reader.list_predictions(
        limit=limit,
        offset=offset,
        model_name=model_name,
        review_status=review_status,
    )


@router.get("/assets/{asset_id}", response_model=VisualMetadataPage)
def get_asset_visual_metadata(
    asset_id: AssetPath,
    reader: Reader,
    limit: Limit = 20,
    offset: Offset = 0,
    model_name: ModelFilter = None,
    review_status: ReviewStatus | None = None,
) -> VisualMetadataPage:
    """Return all matching versions, or an empty page for an uncaptured asset."""
    if not reader.asset_exists(asset_id):
        raise HTTPException(404, detail="Asset not found.")
    return reader.list_predictions(
        asset_id=asset_id,
        limit=limit,
        offset=offset,
        model_name=model_name,
        review_status=review_status,
    )


@router.get("/records/{prediction_id}", response_model=VisualMetadataDetail)
def get_visual_metadata_record(prediction_id: PredictionPath, reader: Reader):
    """Return full stored model responses and safe execution provenance."""
    detail = reader.get_prediction(prediction_id)
    if detail is None:
        raise HTTPException(404, detail="Visual metadata prediction not found.")
    return detail
