"""REST API for managing aesthetic preference profiles."""

import logging
from uuid import UUID

from fastapi import APIRouter, HTTPException, Query, Response, status
from pydantic import BaseModel
from sqlalchemy.exc import SQLAlchemyError

from visual_asset_intelligence.database.repositories.preference_repository import (
    PreferenceRepository,
)
from visual_asset_intelligence.database.session import create_session
from visual_asset_intelligence.schemas.preferences import (
    PreferenceProfile,
    StoredPreferenceProfile,
)

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/profiles",
    tags=["Preference Profiles"],
)


class ProfileListResponse(BaseModel):
    """Paginated preference profiles."""

    total: int
    count: int
    limit: int
    offset: int
    profiles: list[StoredPreferenceProfile]


@router.post(
    "",
    response_model=StoredPreferenceProfile,
    status_code=status.HTTP_201_CREATED,
)
def create_profile(
    profile: PreferenceProfile,
) -> StoredPreferenceProfile:
    """Create and persist a preference profile."""

    try:
        with create_session() as session:
            repository = PreferenceRepository(session)
            result = repository.create(profile)
            session.commit()
            return result

    except SQLAlchemyError as exc:
        logger.exception("Profile creation failed.")

        raise HTTPException(
            status_code=503,
            detail="Profile database operation failed.",
        ) from exc


@router.get(
    "",
    response_model=ProfileListResponse,
)
def list_profiles(
    limit: int = Query(default=100, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
) -> ProfileListResponse:
    """Return a paginated list of preference profiles."""

    try:
        with create_session() as session:
            repository = PreferenceRepository(session)

            profiles = repository.list_profiles(
                limit=limit,
                offset=offset,
            )

            total = repository.count()

            return ProfileListResponse(
                total=total,
                count=len(profiles),
                limit=limit,
                offset=offset,
                profiles=profiles,
            )

    except SQLAlchemyError as exc:
        logger.exception("Profile listing failed.")

        raise HTTPException(
            status_code=503,
            detail="Profile database operation failed.",
        ) from exc


@router.get(
    "/{profile_id}",
    response_model=StoredPreferenceProfile,
)
def get_profile(
    profile_id: UUID,
) -> StoredPreferenceProfile:
    """Retrieve a stored preference profile."""

    try:
        with create_session() as session:
            repository = PreferenceRepository(session)
            profile = repository.get(profile_id)

            if profile is None:
                raise HTTPException(
                    status_code=404,
                    detail="Preference profile not found.",
                )

            return profile

    except SQLAlchemyError as exc:
        logger.exception("Profile retrieval failed.")

        raise HTTPException(
            status_code=503,
            detail="Profile database operation failed.",
        ) from exc


@router.put(
    "/{profile_id}",
    response_model=StoredPreferenceProfile,
)
def update_profile(
    profile_id: UUID,
    profile: PreferenceProfile,
) -> StoredPreferenceProfile:
    """Replace the contents of an existing profile."""

    try:
        with create_session() as session:
            repository = PreferenceRepository(session)

            result = repository.update(
                profile_id,
                profile,
            )

            if result is None:
                raise HTTPException(
                    status_code=404,
                    detail="Preference profile not found.",
                )

            session.commit()

            return result

    except SQLAlchemyError as exc:
        logger.exception("Profile update failed.")

        raise HTTPException(
            status_code=503,
            detail="Profile database operation failed.",
        ) from exc


@router.delete(
    "/{profile_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    response_class=Response,
)
def delete_profile(
    profile_id: UUID,
) -> Response:
    """Delete a profile and its associated preferences."""

    try:
        with create_session() as session:
            repository = PreferenceRepository(session)

            deleted = repository.delete(profile_id)

            if not deleted:
                raise HTTPException(
                    status_code=404,
                    detail="Preference profile not found.",
                )

            session.commit()

            return Response(
                status_code=status.HTTP_204_NO_CONTENT,
            )

    except SQLAlchemyError as exc:
        logger.exception("Profile deletion failed.")

        raise HTTPException(
            status_code=503,
            detail="Profile database operation failed.",
        ) from exc
