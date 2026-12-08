"""Synchronize image metadata and indexed embedding records."""

from datetime import datetime, timezone

from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from visual_asset_intelligence.database.models import EmbeddingRecord
from visual_asset_intelligence.database.qdrant_store import (
    QdrantVectorStore,
)
from visual_asset_intelligence.database.repositories.asset_repository import (
    AssetRepository,
)
from visual_asset_intelligence.schemas.image import ImageMetadata


def synchronize_metadata(
    session: Session,
    store: QdrantVectorStore,
    assets: list[ImageMetadata],
) -> dict[str, int]:
    """Register assets and their available indexed embeddings."""

    repository = AssetRepository(session)

    indexed = 0
    missing = 0

    for asset in assets:
        repository.upsert(asset)

        try:
            payload = store.get_payload(asset.asset_id)

        except KeyError:
            missing += 1
            continue

        statement = insert(EmbeddingRecord).values(
            asset_id=asset.asset_id,
            model_name=payload["model_name"],
            model_version=payload.get(
                "model_version",
                "unrecorded",
            ),
            collection_name=store.collection_name,
            vector_dim=payload["embedding_dim"],
            indexed_at=datetime.now(timezone.utc),
        )

        statement = statement.on_conflict_do_update(
            constraint="uq_asset_embedding",
            set_={
                "vector_dim": statement.excluded.vector_dim,
            },
        )

        session.execute(statement)

        indexed += 1

    return {
        "processed_assets": len(assets),
        "registered_embeddings": indexed,
        "missing_embeddings": missing,
    }
