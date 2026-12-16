"""Resolve inline and persisted recommendation profiles."""

from visual_asset_intelligence.core.exceptions import (
    ProfileNotFoundError,
)
from visual_asset_intelligence.database.repositories.preference_repository import (
    PreferenceRepository,
)
from visual_asset_intelligence.schemas.preferences import (
    PreferenceProfile,
)
from visual_asset_intelligence.schemas.recommendation import (
    RecommendationRequest,
)


def resolve_preference_profile(
    request: RecommendationRequest,
    repository: PreferenceRepository,
) -> PreferenceProfile | None:
    """Resolve the requested preference profile."""

    if request.preference_profile is not None:
        return request.preference_profile

    if request.preference_profile_id is not None:
        profile = repository.get(request.preference_profile_id)

        if profile is None:
            raise ProfileNotFoundError(request.preference_profile_id)

        return profile

    return None
