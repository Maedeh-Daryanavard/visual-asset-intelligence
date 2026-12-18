"""Validate the bounded catalog language against the isolated evaluation database."""

import argparse
import json
from collections import Counter
from contextlib import contextmanager
from math import isclose
from pathlib import Path
from statistics import mean
from typing import get_args

from sqlalchemy import func, select, text

from visual_asset_intelligence.agent.catalog_questions import plan_catalog_question
from visual_asset_intelligence.agent.live_runtime import read_only_session
from visual_asset_intelligence.database.catalog_queries import (
    AESTHETIC_MODEL,
    CatalogQueryService,
    parameterized_sql,
)
from visual_asset_intelligence.database.models import (
    AestheticPredictionRecord,
    Asset,
    AttributePredictionRecord,
    EmbeddingRecord,
    VisualMetadataRecord,
)
from visual_asset_intelligence.datasets.manifest import verify_manifest
from visual_asset_intelligence.schemas.agent_tools import SceneLabel

EVALUATION_DB = "visual_asset_intelligence_evaluation"
SCENES = set(get_args(SceneLabel))


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


@contextmanager
def evaluation_session():
    with read_only_session() as session:
        require(
            session.scalar(text("SELECT current_database()")) == EVALUATION_DB,
            "Refusing to query a database other than the evaluation database.",
        )
        require(
            session.scalar(text("SHOW transaction_read_only")) == "on",
            "The database transaction is not read-only.",
        )
        yield session


def snapshot(version):
    """Independent Python reference on the small evaluation catalog."""
    prediction = AestheticPredictionRecord
    metadata = VisualMetadataRecord
    with evaluation_session() as session:
        assets = dict(session.execute(select(Asset.asset_id, Asset.filename)).all())
        latest = {}
        for asset_id, scene, score in session.execute(
            select(
                prediction.asset_id, prediction.scene_label, prediction.overall_score
            )
            .where(
                prediction.model_name == AESTHETIC_MODEL,
                prediction.model_version == version,
            )
            .order_by(
                prediction.asset_id,
                prediction.predicted_at.desc(),
                prediction.id.desc(),
            )
        ):
            latest.setdefault(
                asset_id, (scene if scene in SCENES else "unrecognized", score)
            )
        observations = set(
            session.execute(select(metadata.asset_id, metadata.review_status)).all()
        )
        counts = {
            model.__tablename__: session.scalar(select(func.count()).select_from(model))
            for model in (
                Asset,
                EmbeddingRecord,
                AestheticPredictionRecord,
                AttributePredictionRecord,
                VisualMetadataRecord,
            )
        }
    return assets, latest, observations, counts


def expected_rows(query, assets, latest, observations):
    operation = query.operation
    if operation == "asset_count":
        return [{"asset_count": len(assets)}]
    if operation == "visual_metadata_coverage":
        approved = {asset for asset, status in observations if status == "approved"}
        unreviewed = {asset for asset, status in observations if status == "unreviewed"}
        return [
            {
                "catalog_assets": len(assets),
                "with_nonrejected_metadata": len(approved | unreviewed),
                "with_approved_metadata": len(approved),
                "with_unreviewed_metadata": len(unreviewed),
            }
        ]
    distribution = Counter(scene for scene, _ in latest.values())
    if operation == "scene_count":
        return [{"scene": query.scene, "asset_count": distribution[query.scene]}]
    if operation == "scene_distribution":
        return [
            {"scene": scene, "asset_count": count}
            for scene, count in sorted(distribution.items())
        ]
    selected = {
        asset_id: (scene, score)
        for asset_id, (scene, score) in latest.items()
        if query.scene is None or query.scene == scene
    }
    if operation == "aesthetic_summary":
        scores = [score for _, score in selected.values()]
        return [
            {
                "asset_count": len(scores),
                "mean_score": mean(scores) if scores else None,
                "min_score": min(scores) if scores else None,
                "max_score": max(scores) if scores else None,
            }
        ]
    if operation == "top_aesthetic":
        ranked = sorted(selected, key=lambda asset: (-selected[asset][1], asset))
        return [
            {
                "asset_id": asset,
                "filename": assets[asset],
                "scene": selected[asset][0],
                "aesthetic_score": selected[asset][1],
            }
            for asset in ranked[: query.effective_limit]
        ]
    raise RuntimeError("Unexpected validation operation.")


def equivalent(actual, expected):
    if len(actual) != len(expected):
        return False
    for row, reference in zip(actual, expected, strict=True):
        if row.keys() != reference.keys():
            return False
        for key, value in reference.items():
            if isinstance(value, float):
                if not isinstance(row[key], float) or not isclose(
                    row[key], value, rel_tol=1e-10, abs_tol=1e-12
                ):
                    return False
            elif row[key] != value:
                return False
    return True


def run(args):
    manifest = verify_manifest(args.manifest, Path(".").resolve())
    ids = {sample["asset_id"] for sample in manifest["samples"]}
    require(len(ids) == 872, "Expected the content-safe evaluation manifest.")
    previous = json.loads(args.live_tools_report.read_text(encoding="utf-8"))
    require(
        previous["status"] == "passed"
        and previous["database"] == EVALUATION_DB
        and previous["manifest_sha256"] == manifest["manifest_sha256"],
        "Previous live-tools report does not match the evaluation catalog.",
    )
    version = previous["aesthetic_model_version"]
    before = snapshot(version)
    assets, latest, observations, counts = before
    require(set(assets) == ids, "Database and manifest asset IDs differ.")
    require(set(latest) == ids, "Expected stored IAQA predictions for all 872 assets.")
    print("PASS: verified evaluation database, read-only transaction and manifest")

    service = CatalogQueryService(
        aesthetic_model_version=version, session_factory=evaluation_session
    )
    questions = [
        "How many images are in the catalog?",
        "How many landscape images?",
        "Count images by scene",
        "What is the average aesthetic score?",
        "What is the average aesthetic score for landscape images?",
        "Top 5 images by aesthetic score",
        "Show the top 3 landscape images by aesthetic score",
        "How many images have visual metadata?",
    ]
    records = []
    for question in questions:
        query = plan_catalog_question(question)
        require(query is not None, f"Question not recognized: {question}")
        result = service.execute(query)
        reference = expected_rows(query, assets, latest, observations)
        require(equivalent(result.rows, reference), f"Query mismatch: {question}")
        records.append(
            {
                "question": question,
                "sql_template": parameterized_sql(
                    query, aesthetic_model_version=version
                ),
                "evidence": result.model_dump(mode="json"),
            }
        )
        print(f"PASS: {question}")
        print(json.dumps(result.rows, ensure_ascii=False, allow_nan=False))

    blocked_questions = [
        "SELECT * FROM assets",
        "Count images; DROP TABLE assets",
        "Count images and delete them",
        "Top 100 images by aesthetic score",
        "How many landscape' OR 1=1 images?",
        "Show the average income of users",
    ]
    for question in blocked_questions:
        require(plan_catalog_question(question) is None, "Unsafe plan was accepted.")
    print("PASS: unsupported and malformed requests rejected without execution")

    require(snapshot(version) == before, "Evaluation catalog inventory changed.")
    print("PASS: database counts and reference inventories unchanged")

    report = {
        "status": "passed",
        "database": EVALUATION_DB,
        "manifest_sha256": manifest["manifest_sha256"],
        "aesthetic_model_version": version,
        "counts": counts,
        "queries_passed": len(records),
        "rejected_questions": len(blocked_questions),
        "records": records,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(f"Report: {args.output}")
    print("CATALOG QUERY VALIDATION PASSED")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--live-tools-report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
