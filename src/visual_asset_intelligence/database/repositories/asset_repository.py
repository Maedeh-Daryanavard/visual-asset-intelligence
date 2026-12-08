"""Database operations for visual assets."""

from sqlalchemy import func, select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from visual_asset_intelligence.database.models import Asset
from visual_asset_intelligence.schemas.image import ImageMetadata


class AssetRepository:
    """Manage relational visual asset records."""

    def __init__(self, session: Session) -> None:
        self.session = session

    def upsert(self, metadata: ImageMetadata) -> None:
        """Insert or update an asset."""

        values = metadata.model_dump()

        statement = insert(Asset).values(**values)

        statement = statement.on_conflict_do_update(
            index_elements=[Asset.asset_id],
            set_={
                key: value
                for key, value in values.items()
                if key not in {"asset_id", "ingested_at"}
            },
        )

        self.session.execute(statement)

    def get(self, asset_id: str) -> Asset | None:
        """Retrieve an asset by its identifier."""

        return self.session.get(Asset, asset_id)

    def count(self) -> int:
        """Return the number of registered assets."""

        statement = select(func.count()).select_from(Asset)

        return int(self.session.scalar(statement) or 0)
