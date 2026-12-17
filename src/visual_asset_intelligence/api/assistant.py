"""Local-development API for previewing and confirming bounded image actions."""

import logging

from fastapi import APIRouter, HTTPException, Request, Response

from visual_asset_intelligence.agent.assistant_service import (
    AssistantBusyError,
    AssistantService,
    InvalidConfirmationError,
    PendingPlanCapacityError,
)
from visual_asset_intelligence.agent.errors import ToolError
from visual_asset_intelligence.schemas.agent_orchestration import AgentRequest, AgentRun
from visual_asset_intelligence.schemas.assistant import (
    AssistantCancel,
    AssistantCancelled,
    AssistantConfig,
    AssistantConfirmation,
    AssistantPreview,
)

router = APIRouter(prefix="/assistant", tags=["Visual Intelligence Assistant"])
logger = logging.getLogger(__name__)


def _get_service(request: Request) -> AssistantService:
    service = getattr(request.app.state, "assistant_service", None)
    if service is None:
        raise HTTPException(503, detail="Assistant is disabled or unavailable.")
    return service


@router.get("/config", response_model=AssistantConfig)
def assistant_config(request: Request):
    service = getattr(request.app.state, "assistant_service", None)
    if service is None:
        return AssistantConfig(enabled=False)
    return service.configuration()


@router.post("/plan", response_model=AssistantPreview)
def assistant_plan(payload: AgentRequest, request: Request, response: Response):
    response.headers["Cache-Control"] = "no-store"
    service = _get_service(request)
    try:
        return service.preview(payload)
    except (AssistantBusyError, PendingPlanCapacityError) as exc:
        raise HTTPException(429, detail="Assistant is busy or at capacity.") from exc


@router.post("/execute", response_model=AgentRun)
def assistant_execute(
    payload: AssistantConfirmation,
    request: Request,
    response: Response,
):
    response.headers["Cache-Control"] = "no-store"
    service = _get_service(request)
    try:
        return service.execute(payload)
    except AssistantBusyError as exc:
        raise HTTPException(429, detail="Assistant is busy.") from exc
    except InvalidConfirmationError as exc:
        raise HTTPException(409, detail="Confirmation is unavailable.") from exc
    except ToolError as exc:
        # Do not expose SQL, files, service exceptions or traceback details.
        logger.warning("Assistant tool execution failed.")
        raise HTTPException(503, detail="Confirmed tool failed.") from exc


@router.post("/cancel", response_model=AssistantCancelled)
def assistant_cancel(payload: AssistantCancel, request: Request, response: Response):
    response.headers["Cache-Control"] = "no-store"
    service = _get_service(request)
    try:
        service.cancel(payload)
    except InvalidConfirmationError as exc:
        raise HTTPException(409, detail="Confirmation is unavailable.") from exc
    return AssistantCancelled()
