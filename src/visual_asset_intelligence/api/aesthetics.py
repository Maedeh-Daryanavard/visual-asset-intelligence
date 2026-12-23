import logging
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Annotated

from fastapi import APIRouter, File, HTTPException, Query, UploadFile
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
from visual_asset_intelligence.ingestion.hashing import calculate_sha256
from visual_asset_intelligence.ingestion.validator import ImageValidationError
from visual_asset_intelligence.mlops.monitoring import observe_prediction
from visual_asset_intelligence.schemas.aesthetics import (
    AestheticPrediction,
    AttributePrediction,
    ScenePrediction,
)
from visual_asset_intelligence.services.iaqa_runtime import (
    MODEL_NAMES,
    IAQABusyError,
    ModelChoice,
    acquire_iaqa_service,
    checked_prediction,
    predict_aesthetics,
    resolve_model,
    serving_catalog,
    serving_info,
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


@contextmanager
def prediction_errors():
    try:
        yield
    except ImageValidationError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc
    except IAQABusyError as exc:
        raise HTTPException(
            status_code=429,
            detail="IAQA inference is busy. Try again later.",
        ) from exc
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        logger.exception("IAQA inference unavailable")
        raise HTTPException(
            status_code=503,
            detail="IAQA inference is currently unavailable.",
        ) from exc


def run_prediction(image_path: Path, model: ModelChoice | None = None):
    with observe_prediction("upload", model) as attempt, prediction_errors():
        if model is None:
            result = predict_aesthetics(image_path)
        else:
            result = predict_aesthetics(image_path, model)
        attempt.completed(result)
        return result


@router.get("/models")
def model_catalog():
    return serving_catalog()


@router.get("/model-info")
def model_info(model: ModelChoice | None = None):
    return serving_info(model)


@router.post(
    "/predict",
    response_model=AestheticPrediction,
)
def predict_uploaded_image(
    file: Annotated[UploadFile, File()],
    model: ModelChoice | None = None,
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

        result = run_prediction(image_path, model)

    # Uploaded images are not automatically registered.
    return result.model_copy(update={"asset_id": None})


@router.post(
    "/predict/{asset_id}",
    response_model=AestheticPrediction,
)
def predict_registered_asset(
    asset_id: str,
    force: bool = False,
    model: ModelChoice | None = None,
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

    # Keep identity lookup, inference and save inside one lease. A concurrent
    # switch cannot make a cache hit or newly saved result belong to another model.
    with (
        observe_prediction("registered", model) as attempt,
        prediction_errors(),
        acquire_iaqa_service(model) as service,
    ):
        name = service.predictor.model_name
        version = service.predictor.model_version
        attempt.bind_model(name, version)
        if not force:
            with create_session() as session:
                existing = AestheticRepository(session).get_latest(
                    asset_id, name, version
                )
                if existing is not None:
                    if calculate_sha256(image_path) != asset_id:
                        raise HTTPException(
                            status_code=409, detail="Asset content has changed."
                        )
                    result = record_to_prediction(existing)
                    attempt.completed(result, cache_hit=True)
                    return result

        result = checked_prediction(service, image_path)
        if result.asset_id != asset_id:
            raise HTTPException(
                status_code=409,
                detail="Asset content has changed.",
            )

        with create_session() as session:
            AestheticRepository(session).save(result)
            session.commit()
        attempt.completed(result)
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
def get_aesthetic_result(
    asset_id: str,
    model: ModelChoice | None = None,
    model_version: Annotated[str | None, Query(min_length=1, max_length=255)] = None,
):
    validate_asset_id(asset_id)
    selected = resolve_model(get_settings(), model)

    with create_session() as session:
        statement = (
            select(AestheticPredictionRecord)
            .where(
                AestheticPredictionRecord.asset_id == asset_id,
                AestheticPredictionRecord.model_name == MODEL_NAMES[selected],
            )
            .order_by(
                AestheticPredictionRecord.predicted_at.desc(),
                AestheticPredictionRecord.id.desc(),
            )
            .limit(1)
        )

        if model_version is not None:
            statement = statement.where(
                AestheticPredictionRecord.model_version == model_version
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
