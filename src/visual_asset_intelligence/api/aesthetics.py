import logging
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Annotated

from fastapi import APIRouter, File, HTTPException, UploadFile
from sqlalchemy import func, select

from visual_asset_intelligence.core.config import get_settings
from visual_asset_intelligence.database.models import (
    AestheticPredictionRecord,
    Asset,
    AttributePredictionRecord,
)
from visual_asset_intelligence.database.repositories.aesthetic_repository import (
    AestheticRepository,
)
from visual_asset_intelligence.database.session import create_session
from visual_asset_intelligence.ingestion.validator import ImageValidationError
from visual_asset_intelligence.schemas.aesthetics import (
    AestheticPrediction,
    AttributePrediction,
    ScenePrediction,
)
from visual_asset_intelligence.services.iaqa_runtime import (
    get_iaqa_service,
    is_model_loaded,
    predict_aesthetics,
)

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/aesthetics",
    tags=["Aesthetic Intelligence"],
)

MAX_UPLOAD_BYTES = 25 * 1024 * 1024

ALLOWED_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".webp",
    ".bmp",
}


def validate_asset_id(asset_id: str):
    if len(asset_id) != 64 or any(char not in "0123456789abcdef" for char in asset_id):
        raise HTTPException(
            status_code=422,
            detail="Invalid asset ID.",
        )


def run_prediction(image_path: Path):
    try:
        return predict_aesthetics(image_path)

    except ImageValidationError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc

    except (ImportError, FileNotFoundError, RuntimeError) as exc:
        logger.exception("IAQA inference unavailable")

        raise HTTPException(
            status_code=503,
            detail="IAQA inference is currently unavailable.",
        ) from exc


@router.get("/model-info")
def model_info():
    settings = get_settings()

    return {
        "model_name": "scene-aware-vit",
        "backbone": "DINOv2 ViT-S/14",
        "scene_classifier": "ResNet-18",
        "num_scenes": 10,
        "num_attributes": 11,
        "device": settings.iaqa_device,
        "threads": settings.iaqa_threads,
        "enabled": settings.iaqa_enabled,
        "model_loaded": is_model_loaded(),
        "checkpoints_available": (
            settings.iaqa_checkpoint.is_file() and settings.scene_checkpoint.is_file()
        ),
    }


@router.post(
    "/predict",
    response_model=AestheticPrediction,
)
def predict_uploaded_image(
    file: Annotated[UploadFile, File()],
):
    suffix = Path(file.filename or "").suffix.lower()

    if suffix not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail="Unsupported image format.",
        )

    content = file.file.read(MAX_UPLOAD_BYTES + 1)

    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail="Image exceeds the upload limit.",
        )

    with TemporaryDirectory() as temp_dir:
        image_path = Path(temp_dir) / f"query{suffix}"
        image_path.write_bytes(content)

        result = run_prediction(image_path)

    # Uploaded images are not automatically registered.
    return result.model_copy(update={"asset_id": None})


@router.post(
    "/predict/{asset_id}",
    response_model=AestheticPrediction,
)
def predict_registered_asset(
    asset_id: str,
    force: bool = False,
):
    validate_asset_id(asset_id)

    with create_session() as session:
        asset = session.get(Asset, asset_id)

        if asset is None:
            raise HTTPException(
                status_code=404,
                detail="Asset not found.",
            )

        image_path = Path(asset.file_path).resolve()
        allowed_root = Path("data/raw/images").resolve()

        if not image_path.is_relative_to(allowed_root):
            raise HTTPException(
                status_code=403,
                detail="Asset path is outside the allowed directory.",
            )

        if not image_path.is_file():
            raise HTTPException(
                status_code=404,
                detail="Asset image is missing.",
            )

    try:
        service = get_iaqa_service()
    except (ImportError, FileNotFoundError, RuntimeError) as exc:
        logger.exception("IAQA model unavailable")

        raise HTTPException(
            status_code=503,
            detail="IAQA model is unavailable.",
        ) from exc

    if not force:
        with create_session() as session:
            repository = AestheticRepository(session)

            existing = repository.get_latest(
                asset_id,
                service.predictor.model_name,
                service.predictor.model_version,
            )

            if existing is not None:
                return record_to_prediction(existing)

    result = run_prediction(image_path)

    if result.asset_id != asset_id:
        raise HTTPException(
            status_code=409,
            detail="Asset content has changed.",
        )

    with create_session() as session:
        repository = AestheticRepository(session)
        repository.save(result)
        session.commit()

    return result


def record_to_prediction(record):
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
            AttributePrediction(
                name=attribute.attribute_name,
                score=attribute.score,
            )
            for attribute in record.attributes
        ],
        inference_time_ms=record.inference_time_ms,
        predicted_at=record.predicted_at,
    )


@router.get(
    "/results/{asset_id}",
    response_model=AestheticPrediction,
)
def get_aesthetic_result(asset_id: str):
    validate_asset_id(asset_id)

    with create_session() as session:
        statement = (
            select(AestheticPredictionRecord)
            .where(AestheticPredictionRecord.asset_id == asset_id)
            .order_by(
                AestheticPredictionRecord.predicted_at.desc(),
                AestheticPredictionRecord.id.desc(),
            )
            .limit(1)
        )

        record = session.scalar(statement)

        if record is None:
            raise HTTPException(
                status_code=404,
                detail="Aesthetic prediction not found.",
            )

        return record_to_prediction(record)


@router.get("/stats")
def aesthetic_stats():
    with create_session() as session:
        total_assets = session.scalar(select(func.count()).select_from(Asset))

        total_predictions = session.scalar(
            select(func.count()).select_from(AestheticPredictionRecord)
        )

        predicted_assets = session.scalar(
            select(func.count(func.distinct(AestheticPredictionRecord.asset_id)))
        )

        total_attributes = session.scalar(
            select(func.count()).select_from(AttributePredictionRecord)
        )

        return {
            "total_assets": total_assets,
            "predicted_assets": predicted_assets,
            "total_predictions": total_predictions,
            "total_attributes": total_attributes,
            "coverage_percent": (
                100 * predicted_assets / total_assets if total_assets else 0
            ),
        }
