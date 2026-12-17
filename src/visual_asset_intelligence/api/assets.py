"""Read-only public metadata endpoints for the asset explorer."""

import logging
from typing import Annotated, Literal

from fastapi import APIRouter, HTTPException, Path, Query
from sqlalchemy import func, select
from sqlalchemy.exc import SQLAlchemyError

from visual_asset_intelligence.database.models import Asset
from visual_asset_intelligence.database.session import create_session
from visual_asset_intelligence.schemas.asset_browser import (
    AssetPage,
    AssetSummary,
)

router = APIRouter(prefix="/assets", tags=["Asset Explorer"])
logger = logging.getLogger(__name__)


def _public_columns():
    return (
        Asset.asset_id,
        Asset.filename,
        Asset.file_size_bytes,
        Asset.width,
        Asset.height,
        Asset.image_format,
        Asset.color_mode,
        Asset.aspect_ratio,
        Asset.ingested_at,
    )


@router.get("", response_model=AssetPage)
def list_assets(
    limit: Annotated[int, Query(ge=1, le=100)] = 12,
    offset: Annotated[int, Query(ge=0)] = 0,
    filename: Annotated[str | None, Query(max_length=100)] = None,
    image_format: Literal["JPEG", "PNG", "WEBP", "BMP"] | None = None,
    orientation: Literal["landscape", "portrait", "square"] | None = None,
) -> AssetPage:
    """List metadata with stable ordering and optional filters."""
    conditions = []
    if filename and filename.strip():
        conditions.append(Asset.filename.icontains(filename.strip(), autoescape=True))
    if image_format is not None:
        conditions.append(Asset.image_format == image_format)
    if orientation == "landscape":
        conditions.append(Asset.width > Asset.height)
    elif orientation == "portrait":
        conditions.append(Asset.width < Asset.height)
    elif orientation == "square":
        conditions.append(Asset.width == Asset.height)

    try:
        with create_session() as session:
            total = session.scalar(
                select(func.count()).select_from(Asset).where(*conditions)
            )
            rows = (
                session.execute(
                    select(*_public_columns())
                    .where(*conditions)
                    .order_by(Asset.asset_id)
                    .offset(offset)
                    .limit(limit)
                )
                .mappings()
                .all()
            )
            assets = [AssetSummary.model_validate(dict(row)) for row in rows]
            return AssetPage(
                total=int(total or 0),
                count=len(assets),
                limit=limit,
                offset=offset,
                assets=assets,
            )
    except SQLAlchemyError as exc:
        logger.warning("Asset metadata listing unavailable.")
        raise HTTPException(
            503, detail="Asset metadata database is unavailable."
        ) from exc


@router.get("/{asset_id}", response_model=AssetSummary)
def get_asset(
    asset_id: Annotated[str, Path(pattern=r"^[a-f0-9]{64}$")],
) -> AssetSummary:
    """Return one registered asset without exposing its file path."""
    try:
        with create_session() as session:
            row = (
                session.execute(
                    select(*_public_columns()).where(Asset.asset_id == asset_id)
                )
                .mappings()
                .one_or_none()
            )
            if row is None:
                raise HTTPException(404, detail="Asset not found.")
            return AssetSummary.model_validate(dict(row))
    except SQLAlchemyError as exc:
        logger.warning("Asset metadata lookup unavailable.")
        raise HTTPException(
            503, detail="Asset metadata database is unavailable."
        ) from exc
