"""Domain-specific exceptions for visual asset intelligence."""

from uuid import UUID


class VisualAssetIntelligenceError(Exception):
    """Base exception for application-specific errors."""


class AssetNotFoundError(VisualAssetIntelligenceError, KeyError):
    """Raised when an indexed asset cannot be found."""

    def __init__(self, asset_id: str) -> None:
        self.asset_id = asset_id
        super().__init__(f"Indexed asset not found: {asset_id}")


class ProfileNotFoundError(VisualAssetIntelligenceError):
    """Raised when a requested preference profile does not exist."""

    def __init__(self, profile_id: UUID) -> None:
        self.profile_id = profile_id

        super().__init__(f"Preference profile not found: {profile_id}")
