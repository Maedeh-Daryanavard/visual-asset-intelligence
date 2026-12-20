"""Read-only numerical ranking and opt-in fixed-scene visual explanations."""

import hashlib
import json
import logging
from threading import BoundedSemaphore

from fastapi import APIRouter, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.routing import APIRoute

from visual_asset_intelligence.schemas.visual_xai import (
    VisualLimeRequest,
    VisualLimeResult,
)
from visual_asset_intelligence.schemas.xai import (
    MAX_BODY_BYTES,
    AttributionRequest,
    CounterfactualRequest,
    ShapRequest,
    WhatIfRequest,
    XaiConfig,
    XaiResult,
)
from visual_asset_intelligence.xai.counterfactual import find_counterfactual, simulate
from visual_asset_intelligence.xai.ranking import audit_response
from visual_asset_intelligence.xai.shapley import explain_shap
from visual_asset_intelligence.xai.visual_runtime import (
    VisualXaiError,
    explain_visual,
    visual_configuration,
)

NO_STORE = {"Cache-Control": "no-store"}
_SLOT = BoundedSemaphore(1)
_VISUAL_SLOT = BoundedSemaphore(1)
logger = logging.getLogger(__name__)


class BoundedEvidenceRoute(APIRoute):
    """Limit POST evidence before JSON parsing; do not echo invalid bodies."""

    def get_route_handler(self):
        handler = super().get_route_handler()

        async def bounded(request: Request):
            if request.method == "POST":
                body = bytearray()
                async for chunk in request.stream():
                    if len(body) + len(chunk) > MAX_BODY_BYTES:
                        return JSONResponse(
                            status_code=413,
                            content={"detail": "Recommendation evidence is too large."},
                            headers=NO_STORE,
                        )
                    body.extend(chunk)
                data = bytes(body)
                del body
                sent = False
                original_receive = request.receive

                async def receive():
                    nonlocal sent
                    if sent:
                        return await original_receive()
                    sent = True
                    return {"type": "http.request", "body": data, "more_body": False}

                request = Request(request.scope, receive=receive)
            try:
                response = await handler(request)
            except RequestValidationError:
                return JSONResponse(
                    status_code=422,
                    content={"detail": "Invalid XAI request schema."},
                    headers=NO_STORE,
                )
            response.headers.update(NO_STORE)
            return response

        return bounded


router = APIRouter(
    prefix="/xai", tags=["Explainable AI"], route_class=BoundedEvidenceRoute
)


def _explain(operation, recommendation, compute):
    if not _SLOT.acquire(blocking=False):
        raise HTTPException(429, "XAI computation is busy.", headers=NO_STORE)
    try:
        result = compute()
        encoded = json.dumps(
            recommendation.model_dump(mode="json"),
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
        return XaiResult(
            operation=operation,
            evidence_sha256=hashlib.sha256(encoded).hexdigest(),
            result=result,
        )
    except ValueError as exc:
        # Never echo client-provided filenames, arbitrary strings or raw evidence.
        raise HTTPException(
            422,
            "Evidence or requested comparison is inconsistent or unsupported.",
            headers=NO_STORE,
        ) from exc
    finally:
        _SLOT.release()


@router.get("/config", response_model=XaiConfig)
def configuration(response: Response):
    response.headers.update(NO_STORE)
    visual = visual_configuration()
    return XaiConfig(
        operations=["attribution", "shap", "what_if", "counterfactual"],
        visual_lime_available=visual.available,
        visual_lime=visual,
    )


@router.post("/ranking/attribution", response_model=XaiResult)
def attribution(payload: AttributionRequest):
    return _explain(
        "attribution",
        payload.recommendation,
        lambda: audit_response(
            payload.recommendation, compare_ranks=payload.compare_ranks
        ),
    )


@router.post("/ranking/shap", response_model=XaiResult)
def shap(payload: ShapRequest):
    return _explain(
        "shap",
        payload.recommendation,
        lambda: explain_shap(
            payload.recommendation,
            target_rank=payload.target_rank,
            reference_ranks=payload.reference_ranks,
        ),
    )


@router.post("/ranking/what-if", response_model=XaiResult)
def what_if(payload: WhatIfRequest):
    return _explain(
        "what_if",
        payload.recommendation,
        lambda: simulate(payload.recommendation, payload.scenario),
    )


@router.post("/ranking/counterfactual", response_model=XaiResult)
def counterfactual(payload: CounterfactualRequest):
    return _explain(
        "counterfactual",
        payload.recommendation,
        lambda: find_counterfactual(payload.recommendation, payload.goal),
    )


@router.post("/visual/lime", response_model=VisualLimeResult)
def visual_lime(payload: VisualLimeRequest):
    if not _VISUAL_SLOT.acquire(blocking=False):
        raise HTTPException(429, "Visual LIME is busy.", headers=NO_STORE)
    try:
        return explain_visual(payload)
    except VisualXaiError as exc:
        raise HTTPException(exc.status_code, exc.detail, headers=NO_STORE) from exc
    except Exception as exc:
        # Do not expose paths, credentials, or model internals in error bodies.
        logger.warning("Visual LIME failed (%s).", type(exc).__name__)
        raise HTTPException(
            503, "Visual LIME could not complete.", headers=NO_STORE
        ) from exc
    finally:
        _VISUAL_SLOT.release()
