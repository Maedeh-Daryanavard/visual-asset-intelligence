"""Read-only local monitoring API; no client-supplied paths or policies."""

import logging
from threading import Lock
from typing import Annotated

from fastapi import APIRouter, HTTPException, Query, Response
from pydantic import BaseModel, ConfigDict, Field

from visual_asset_intelligence.mlops.alert_policy import MAX_QUERY_EVENTS
from visual_asset_intelligence.mlops.monitoring import MonitoringSettings
from visual_asset_intelligence.mlops.monitoring_runtime import (
    DEFAULT_QUERY_LIMIT,
    configuration,
    snapshot,
)

router = APIRouter(prefix="/monitoring", tags=["Model Monitoring"])
logger = logging.getLogger(__name__)
_REPORT_LOCK = Lock()


class MonitoringQuery(BaseModel):
    model_config = ConfigDict(extra="forbid")
    window_minutes: int = Field(default=60, ge=1, le=1440)
    limit: int = Field(default=DEFAULT_QUERY_LIMIT, ge=1, le=MAX_QUERY_EVENTS)


def _settings():
    try:
        return MonitoringSettings.from_env()
    except Exception as exc:
        logger.warning("Monitoring configuration is invalid.")
        raise HTTPException(503, detail="Monitoring is unavailable.") from exc


@router.get("/config")
def monitoring_config(response: Response):
    response.headers["Cache-Control"] = "no-store"
    try:
        return configuration(_settings())
    except HTTPException:
        raise
    except Exception as exc:
        logger.warning("Monitoring configuration is unavailable.")
        raise HTTPException(503, detail="Monitoring is unavailable.") from exc


def _report(query, response, *, include_drift, include_alerts):
    response.headers["Cache-Control"] = "no-store"
    settings = _settings()
    if not settings.enabled:
        raise HTTPException(503, detail="Monitoring is disabled.")
    if not _REPORT_LOCK.acquire(blocking=False):
        raise HTTPException(429, detail="Monitoring report is busy.")
    try:
        return snapshot(
            settings,
            window_minutes=query.window_minutes,
            limit=query.limit,
            include_drift=include_drift,
            include_alerts=include_alerts,
        )
    except Exception as exc:
        logger.warning("Monitoring report could not be generated.")
        raise HTTPException(503, detail="Monitoring report is unavailable.") from exc
    finally:
        _REPORT_LOCK.release()


@router.get("/performance")
def monitoring_performance(
    query: Annotated[MonitoringQuery, Query()], response: Response
):
    return _report(query, response, include_drift=False, include_alerts=False)[
        "performance"
    ]


@router.get("/drift")
def monitoring_drift(query: Annotated[MonitoringQuery, Query()], response: Response):
    return _report(query, response, include_drift=True, include_alerts=False)["drift"]


@router.get("/alerts")
def monitoring_alerts(query: Annotated[MonitoringQuery, Query()], response: Response):
    return _report(query, response, include_drift=True, include_alerts=True)["alerts"]


@router.get("/snapshot")
def monitoring_snapshot(query: Annotated[MonitoringQuery, Query()], response: Response):
    return _report(query, response, include_drift=True, include_alerts=True)
