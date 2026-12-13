"""SQLAlchemy repository for structured asset filtering."""

from sqlalchemy import select
from sqlalchemy.orm import Session

from visual_asset_intelligence.database.models import Asset
from visual_asset_intelligence.schemas.metadata_filter import (
    MetadataFilter,
)


class MetadataFilterRepository:
    """Find assets satisfying structured metadata constraints."""

    def __init__(self, session: Session) -> None:
        self.session = session

    def find_asset_ids(
        self,
        filters: MetadataFilter,
    ) -> list[str]:
        """Return asset IDs matching all supplied filters."""

        statement = select(Asset.asset_id)

        conditions = []

        if filters.min_width is not None:
            conditions.append(Asset.width >= filters.min_width)

        if filters.max_width is not None:
            conditions.append(Asset.width <= filters.max_width)

        if filters.min_height is not None:
            conditions.append(Asset.height >= filters.min_height)

        if filters.max_height is not None:
            conditions.append(Asset.height <= filters.max_height)

        if filters.image_format is not None:
            conditions.append(Asset.image_format == filters.image_format)

        if filters.orientation == "landscape":
            conditions.append(Asset.width > Asset.height)

        elif filters.orientation == "portrait":
            conditions.append(Asset.width < Asset.height)

        elif filters.orientation == "square":
            conditions.append(Asset.width == Asset.height)

        if filters.min_aspect_ratio is not None:
            conditions.append(Asset.aspect_ratio >= filters.min_aspect_ratio)

        if filters.max_aspect_ratio is not None:
            conditions.append(Asset.aspect_ratio <= filters.max_aspect_ratio)

        if filters.max_file_size_bytes is not None:
            conditions.append(Asset.file_size_bytes <= filters.max_file_size_bytes)

        if conditions:
            statement = statement.where(*conditions)

        statement = statement.order_by(Asset.asset_id)

        return list(self.session.scalars(statement).all())
