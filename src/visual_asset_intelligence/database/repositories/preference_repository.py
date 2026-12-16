"""Database operations for explicit user preference profiles."""

from datetime import datetime, timezone
from uuid import UUID

from sqlalchemy import func, select
from sqlalchemy.orm import Session, selectinload

from visual_asset_intelligence.database.models.preference import (
    AttributePreferenceRecord,
    UserProfileRecord,
)
from visual_asset_intelligence.schemas.preferences import (
    AttributePreference,
    PreferenceProfile,
    StoredPreferenceProfile,
)


class PreferenceRepository:
    """Create, retrieve, update, and delete preference profiles."""

    def __init__(self, session: Session) -> None:
        self.session = session

    @staticmethod
    def to_schema(
        record: UserProfileRecord,
    ) -> StoredPreferenceProfile:
        """Convert an ORM record into a validated schema."""

        return StoredPreferenceProfile(
            profile_id=record.profile_id,
            name=record.name,
            created_at=record.created_at,
            updated_at=record.updated_at,
            preferences=[
                AttributePreference(
                    attribute_name=item.attribute_name,
                    target=item.target,
                    importance=item.importance,
                )
                for item in sorted(
                    record.preferences,
                    key=lambda item: item.attribute_name,
                )
            ],
        )

    def create(
        self,
        profile: PreferenceProfile,
    ) -> StoredPreferenceProfile:
        """Create a new preference profile."""

        record = UserProfileRecord(
            name=profile.name,
            preferences=[
                AttributePreferenceRecord(
                    attribute_name=item.attribute_name,
                    target=item.target,
                    importance=item.importance,
                )
                for item in profile.preferences
            ],
        )

        self.session.add(record)
        self.session.flush()

        return self.to_schema(record)

    def get(
        self,
        profile_id: UUID,
    ) -> StoredPreferenceProfile | None:
        """Retrieve a profile and all its preferences."""

        statement = (
            select(UserProfileRecord)
            .options(selectinload(UserProfileRecord.preferences))
            .where(UserProfileRecord.profile_id == profile_id)
        )

        record = self.session.scalar(statement)

        if record is None:
            return None

        return self.to_schema(record)

    def list_profiles(
        self,
        *,
        limit: int = 100,
        offset: int = 0,
    ) -> list[StoredPreferenceProfile]:
        """Return a paginated collection of profiles."""

        if not 1 <= limit <= 100:
            raise ValueError("limit must be between 1 and 100.")

        if offset < 0:
            raise ValueError("offset cannot be negative.")

        statement = (
            select(UserProfileRecord)
            .options(selectinload(UserProfileRecord.preferences))
            .order_by(
                UserProfileRecord.created_at.desc(),
                UserProfileRecord.profile_id,
            )
            .limit(limit)
            .offset(offset)
        )

        records = self.session.scalars(statement).all()

        return [self.to_schema(record) for record in records]

    def count(self) -> int:
        """Count stored profiles."""

        statement = select(func.count()).select_from(UserProfileRecord)

        return int(self.session.scalar(statement) or 0)

    def update(
        self,
        profile_id: UUID,
        profile: PreferenceProfile,
    ) -> StoredPreferenceProfile | None:
        """Replace a profile's name and preferences."""

        statement = (
            select(UserProfileRecord)
            .options(selectinload(UserProfileRecord.preferences))
            .where(UserProfileRecord.profile_id == profile_id)
            .with_for_update()
        )

        record = self.session.scalar(statement)

        if record is None:
            return None

        record.name = profile.name

        record.preferences.clear()

        # Remove previous rows before inserting replacements.
        self.session.flush()

        record.preferences = [
            AttributePreferenceRecord(
                attribute_name=item.attribute_name,
                target=item.target,
                importance=item.importance,
            )
            for item in profile.preferences
        ]

        record.updated_at = datetime.now(timezone.utc)

        self.session.flush()

        return self.to_schema(record)

    def delete(
        self,
        profile_id: UUID,
    ) -> bool:
        """Delete a profile and its dependent preferences."""

        record = self.session.get(
            UserProfileRecord,
            profile_id,
        )

        if record is None:
            return False

        self.session.delete(record)
        self.session.flush()

        return True
