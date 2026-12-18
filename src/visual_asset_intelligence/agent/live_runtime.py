"""Compose existing application services using a caller-owned vector manager."""

from contextlib import contextmanager

from visual_asset_intelligence.agent.live_tools import build_tool_registry


@contextmanager
def read_only_session():
    """PostgreSQL-enforced read-only transaction with a fixed statement timeout."""
    from sqlalchemy import text

    from visual_asset_intelligence.database.session import create_session

    with create_session() as session:
        session.execute(text("SET TRANSACTION READ ONLY"))
        session.execute(text("SET LOCAL statement_timeout = '15s'"))
        yield session
        # The Session context rolls back the read transaction; no commit is needed.


class PostgresAgentCatalog:
    """Read only public metadata, stored IAQA and non-rejected VLM observations."""

    def asset_details(self, asset_id):
        from sqlalchemy import select

        from visual_asset_intelligence.database.models import Asset
        from visual_asset_intelligence.schemas.asset_browser import AssetSummary

        with read_only_session() as session:
            row = (
                session.execute(
                    select(
                        Asset.asset_id,
                        Asset.filename,
                        Asset.file_size_bytes,
                        Asset.width,
                        Asset.height,
                        Asset.image_format,
                        Asset.color_mode,
                        Asset.aspect_ratio,
                        Asset.ingested_at,
                    ).where(Asset.asset_id == asset_id)
                )
                .mappings()
                .one_or_none()
            )
            return AssetSummary.model_validate(dict(row)) if row is not None else None

    def aesthetic_result(self, asset_id, model_version):
        from visual_asset_intelligence.agent.live_tools import AESTHETIC_MODEL
        from visual_asset_intelligence.database.repositories.aesthetic_repository import (  # noqa: E501
            AestheticRepository,
        )
        from visual_asset_intelligence.schemas.aesthetics import (
            AestheticPrediction,
            AttributePrediction,
            ScenePrediction,
        )

        with read_only_session() as session:
            record = AestheticRepository(session).get_latest(
                asset_id, AESTHETIC_MODEL, model_version
            )
            if record is None:
                return None
            return AestheticPrediction(
                asset_id=record.asset_id,
                model_name=record.model_name,
                model_version=record.model_version,
                overall_score=record.overall_score,
                scene=ScenePrediction(
                    label=record.scene_label,
                    class_index=record.scene_class_index,
                    confidence=record.scene_confidence,
                ),
                attributes=[
                    AttributePrediction(name=a.attribute_name, score=a.score)
                    for a in sorted(record.attributes, key=lambda a: a.attribute_name)
                ],
                predicted_at=record.predicted_at,
                inference_time_ms=record.inference_time_ms,
            )

    def visual_metadata(self, asset_id, limit):
        from visual_asset_intelligence.database.repositories.visual_metadata_reader import (  # noqa: E501
            PostgresVisualMetadataReader,
        )

        with read_only_session() as session:
            reader = PostgresVisualMetadataReader(session)
            # Prefer approved evidence; unreviewed is explicitly labeled.
            approved = reader.list_predictions(
                asset_id=asset_id,
                limit=limit,
                offset=0,
                review_status="approved",
            ).predictions
            remaining = limit - len(approved)
            if remaining == 0:
                return approved
            unreviewed = reader.list_predictions(
                asset_id=asset_id,
                limit=remaining,
                offset=0,
                review_status="unreviewed",
            ).predictions
            return approved + unreviewed


def create_live_registry(manager, *, aesthetic_model_version):
    """Reuse the application's vector manager and existing search/ranking engines."""
    from visual_asset_intelligence.database.catalog_queries import CatalogQueryService
    from visual_asset_intelligence.recommendation.engine import RecommendationEngine
    from visual_asset_intelligence.retrieval.hybrid_search import HybridSearchEngine
    from visual_asset_intelligence.retrieval.semantic_search import SemanticSearchEngine
    from visual_asset_intelligence.retrieval.visual_search import VisualSearchEngine

    semantic = SemanticSearchEngine(store=manager.clip_store, lock=manager.lock)
    visual = VisualSearchEngine(manager.dinov2_store)
    recommendation = RecommendationEngine(
        HybridSearchEngine(manager), session_factory=read_only_session
    )

    def search_visual(request):
        with manager.lock:
            return visual.search(request)

    return build_tool_registry(
        catalog=PostgresAgentCatalog(),
        semantic_search=semantic.search,
        visual_search=search_visual,
        recommend=recommendation.recommend,
        aesthetic_model_version=aesthetic_model_version,
        query_catalog=CatalogQueryService(
            aesthetic_model_version=aesthetic_model_version
        ).execute,
    )
