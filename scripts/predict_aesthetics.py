"""Run scene-aware aesthetic prediction and store results."""

import argparse
import json
from pathlib import Path

import torch
from sqlalchemy import select

from visual_asset_intelligence.database.models import Asset
from visual_asset_intelligence.database.repositories.aesthetic_repository import (  # noqa: E501
    AestheticRepository,
)
from visual_asset_intelligence.database.session import (
    create_session,
)
from visual_asset_intelligence.datasets.manifest import verify_manifest
from visual_asset_intelligence.models.iaqa.predictor import (
    IAQAPredictor,
)
from visual_asset_intelligence.models.scene.classifier import (
    SceneClassifier,
)
from visual_asset_intelligence.services.iaqa_service import (
    IAQAService,
)


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--limit",
        type=int,
        default=5,
    )

    parser.add_argument(
        "--threads",
        type=int,
        default=4,
    )

    parser.add_argument(
        "--force",
        action="store_true",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Restrict prediction to a verified dataset manifest.",
    )
    args = parser.parse_args()
    manifest_ids = None

    if args.manifest is not None:
        manifest = verify_manifest(
            args.manifest,
            Path(".").resolve(),
        )

        manifest_ids = {sample["asset_id"] for sample in manifest["samples"]}

        print("Manifest assets:", len(manifest_ids))
    if args.limit <= 0 or args.threads <= 0:
        parser.error("Limit and threads must be positive.")

    torch.set_num_threads(args.threads)

    predictor = IAQAPredictor()
    scene_classifier = SceneClassifier()

    service = IAQAService(
        scene_classifier=scene_classifier,
        predictor=predictor,
    )

    processed = 0
    skipped = 0
    failed = 0

    with create_session() as session:
        statement = select(Asset).order_by(Asset.asset_id)

        if manifest_ids is not None:
            statement = statement.where(Asset.asset_id.in_(manifest_ids))

        assets = session.scalars(statement).all()

        if manifest_ids is not None:
            actual_ids = {asset.asset_id for asset in assets}

            missing_ids = manifest_ids - actual_ids

            if missing_ids:
                raise RuntimeError(
                    f"{len(missing_ids)} manifest assets are missing from the database."
                )

        print("Selected assets:", len(assets))

        repository = AestheticRepository(session)

        for asset in assets:
            if processed + failed >= args.limit:
                break

            existing = repository.get_latest(
                asset.asset_id,
                predictor.model_name,
                predictor.model_version,
            )

            if existing is not None and not args.force:
                skipped += 1
                continue

            path = Path(asset.file_path)

            try:
                prediction = service.predict_image(path)

                if prediction.asset_id != asset.asset_id:
                    raise ValueError("Image content differs from stored asset.")

                repository.save(prediction)

                session.commit()

                processed += 1

                print(
                    f"[{processed}] {asset.filename}: "
                    f"score={prediction.overall_score:.4f}, "
                    f"scene={prediction.scene.label}"
                )

            except Exception as error:
                session.rollback()
                failed += 1

                print(f"Failed: {asset.filename}: {error}")

    print(
        json.dumps(
            {
                "processed": processed,
                "skipped": skipped,
                "failed": failed,
            },
            indent=2,
        )
    )

    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
