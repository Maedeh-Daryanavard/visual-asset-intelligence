"""Domain-specific exceptions for visual asset intelligence."""


class VisualAssetIntelligenceError(Exception):
    """Base exception for application-specific errors."""


class AssetNotFoundError(VisualAssetIntelligenceError, KeyError):
    """Raised when an indexed asset cannot be found."""

    def __init__(self, asset_id: str) -> None:
        self.asset_id = asset_id
        super().__init__(f"Indexed asset not found: {asset_id}")
