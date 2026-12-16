"""Relational database models."""

from visual_asset_intelligence.database.models.aesthetic import (
    AestheticPredictionRecord,
    AttributePredictionRecord,
)
from visual_asset_intelligence.database.models.asset import Asset
from visual_asset_intelligence.database.models.base import Base
from visual_asset_intelligence.database.models.embedding import (
    EmbeddingRecord,
)
from visual_asset_intelligence.database.models.preference import (
    AttributePreferenceRecord,
    UserProfileRecord,
)

__all__ = [
    "Asset",
    "Base",
    "EmbeddingRecord",
    "AestheticPredictionRecord",
    "AttributePredictionRecord",
    "UserProfileRecord",
    "AttributePreferenceRecord",
]
