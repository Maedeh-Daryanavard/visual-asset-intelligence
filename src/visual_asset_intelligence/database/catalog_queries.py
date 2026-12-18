"""Compile a finite catalog query language to parameterized SQLAlchemy SELECTs."""

from collections.abc import Callable
from typing import get_args

from sqlalchemy import case, distinct, func, literal, select
from sqlalchemy.dialects import postgresql
from sqlalchemy.sql import Select

from visual_asset_intelligence.database.models import (
    AestheticPredictionRecord,
    Asset,
    VisualMetadataRecord,
)
from visual_asset_intelligence.schemas.agent_tools import SceneLabel
from visual_asset_intelligence.schemas.catalog_query import (
    AESTHETIC_OPERATIONS,
    CatalogQuery,
    CatalogQueryResult,
    CountRow,
    CoverageRow,
    SceneCountRow,
    SummaryRow,
    TopAssetRow,
)

AESTHETIC_MODEL = "scene-aware-vit"
_SCENE_LABELS = get_args(SceneLabel)
_ROW_MODELS = {
    "asset_count": CountRow,
    "scene_count": SceneCountRow,
    "scene_distribution": SceneCountRow,
    "aesthetic_summary": SummaryRow,
    "top_aesthetic": TopAssetRow,
    "visual_metadata_coverage": CoverageRow,
}


def _version(version: str) -> str:
    if not isinstance(version, str) or not version.strip() or len(version) > 255:
        raise ValueError("A trusted stored aesthetic model version is required.")
    return version


def _validated(query: CatalogQuery) -> CatalogQuery:
    if not isinstance(query, CatalogQuery):
        raise TypeError("Expected a validated CatalogQuery.")
    return CatalogQuery.model_validate(query.model_dump(), strict=True)


def _latest_predictions(version: str):
    prediction = AestheticPredictionRecord
    ranked = (
        select(
            prediction.asset_id,
            prediction.scene_label,
            prediction.overall_score,
            func.row_number()
            .over(
                partition_by=prediction.asset_id,
                order_by=(prediction.predicted_at.desc(), prediction.id.desc()),
            )
            .label("row_number"),
        )
        .where(
            prediction.model_name == AESTHETIC_MODEL,
            prediction.model_version == version,
        )
        .subquery("ranked_predictions")
    )
    return (
        select(
            ranked.c.asset_id,
            case(
                (ranked.c.scene_label.in_(_SCENE_LABELS), ranked.c.scene_label),
                else_="unrecognized",
            ).label("scene"),
            ranked.c.overall_score,
        )
        .where(ranked.c.row_number == 1)
        .subquery("latest_predictions")
    )


def compile_catalog_query(
    query: CatalogQuery, *, aesthetic_model_version: str
) -> Select:
    """Trusted templates only. Never accept SQL strings, names or expressions."""
    query = _validated(query)
    version = _version(aesthetic_model_version)
    operation = query.operation

    if operation == "asset_count":
        return select(func.count().label("asset_count")).select_from(Asset)

    if operation == "visual_metadata_coverage":
        metadata = VisualMetadataRecord
        count_assets = select(func.count()).select_from(Asset).scalar_subquery()
        return select(
            count_assets.label("catalog_assets"),
            func.count(distinct(metadata.asset_id))
            .filter(metadata.review_status.in_(("approved", "unreviewed")))
            .label("with_nonrejected_metadata"),
            func.count(distinct(metadata.asset_id))
            .filter(metadata.review_status == "approved")
            .label("with_approved_metadata"),
            func.count(distinct(metadata.asset_id))
            .filter(metadata.review_status == "unreviewed")
            .label("with_unreviewed_metadata"),
        ).select_from(metadata)

    latest = _latest_predictions(version)
    if operation == "scene_count":
        # The scene is a bound value, including when there are zero matches.
        return (
            select(
                literal(query.scene).label("scene"),
                func.count().label("asset_count"),
            )
            .select_from(latest)
            .where(latest.c.scene == query.scene)
        )

    if operation == "scene_distribution":
        return (
            select(latest.c.scene, func.count().label("asset_count"))
            .group_by(latest.c.scene)
            .order_by(latest.c.scene)
        )

    if operation == "aesthetic_summary":
        statement = select(
            func.count().label("asset_count"),
            func.avg(latest.c.overall_score).label("mean_score"),
            func.min(latest.c.overall_score).label("min_score"),
            func.max(latest.c.overall_score).label("max_score"),
        ).select_from(latest)
        if query.scene is not None:
            statement = statement.where(latest.c.scene == query.scene)
        return statement

    if operation == "top_aesthetic":
        statement = select(
            latest.c.asset_id,
            Asset.filename,
            latest.c.scene,
            latest.c.overall_score.label("aesthetic_score"),
        ).join(Asset, Asset.asset_id == latest.c.asset_id)
        if query.scene is not None:
            statement = statement.where(latest.c.scene == query.scene)
        return statement.order_by(
            latest.c.overall_score.desc(), latest.c.asset_id
        ).limit(query.effective_limit)

    raise ValueError("Unsupported catalog query operation.")


def parameterized_sql(query: CatalogQuery, *, aesthetic_model_version: str) -> str:
    """Diagnostic template with placeholders; never inline parameter values."""
    statement = compile_catalog_query(
        query, aesthetic_model_version=aesthetic_model_version
    )
    return str(statement.compile(dialect=postgresql.dialect()))


class CatalogQueryService:
    """Read from a PostgreSQL read-only transaction and validate bounded evidence."""

    def __init__(
        self,
        *,
        aesthetic_model_version: str,
        session_factory: Callable | None = None,
    ):
        self._version = _version(aesthetic_model_version)
        # Production callers use the existing read-only transaction factory.
        # Injection is for trusted internal tests, not a request option.
        if session_factory is None:
            from visual_asset_intelligence.agent.live_runtime import read_only_session

            session_factory = read_only_session
        self._session_factory = session_factory

    def execute(self, query: CatalogQuery) -> CatalogQueryResult:
        query = _validated(query)
        statement = compile_catalog_query(query, aesthetic_model_version=self._version)
        singleton = query.operation not in {"top_aesthetic", "scene_distribution"}
        if query.operation == "top_aesthetic":
            max_rows = query.effective_limit
        elif query.operation == "scene_distribution":
            max_rows = len(_SCENE_LABELS) + 1
        else:
            max_rows = 1
        with self._session_factory() as session:
            raw_rows = session.execute(statement).mappings().fetchmany(max_rows + 1)
        if len(raw_rows) > max_rows or (singleton and len(raw_rows) != 1):
            raise ValueError("Unexpected catalog result cardinality.")
        row_model = _ROW_MODELS[query.operation]
        rows = [
            row_model.model_validate(dict(row), strict=True).model_dump(mode="json")
            for row in raw_rows
        ]
        uses_aesthetics = query.operation in AESTHETIC_OPERATIONS
        return CatalogQueryResult(
            query=query,
            model_name=AESTHETIC_MODEL if uses_aesthetics else None,
            model_version=self._version if uses_aesthetics else None,
            rows=rows,
        )
