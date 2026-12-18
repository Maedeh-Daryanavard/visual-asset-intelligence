"""Opt-in local RAG API; source lookup is the default, not generated answers."""

import logging

from fastapi import APIRouter, HTTPException, Response

from visual_asset_intelligence.rag.api_runtime import (
    RagBusyError,
    RagConfigurationError,
    RagModeUnavailableError,
    RagQuestionError,
    RagSettings,
    query_documents,
)
from visual_asset_intelligence.schemas.document_rag import (
    RagConfig,
    RagQuery,
    RagResponse,
)

router = APIRouter(prefix="/rag", tags=["Document Intelligence"])
logger = logging.getLogger(__name__)


@router.get("/config", response_model=RagConfig)
def rag_config(response: Response):
    response.headers["Cache-Control"] = "no-store"
    try:
        return RagSettings.from_env().configuration()
    except Exception as exc:
        # Keep paths, configuration details and local model failures private.
        logger.warning("Document RAG configuration is unavailable.")
        raise HTTPException(503, detail="Document RAG is unavailable.") from exc


@router.post("/query", response_model=RagResponse)
def rag_query(payload: RagQuery, response: Response):
    response.headers["Cache-Control"] = "no-store"
    try:
        return query_documents(RagSettings.from_env(), payload)
    except RagModeUnavailableError as exc:
        raise HTTPException(503, detail="Requested RAG mode is disabled.") from exc
    except RagBusyError as exc:
        raise HTTPException(429, detail="Document RAG is busy.") from exc
    except RagQuestionError as exc:
        raise HTTPException(422, detail="Question exceeds reader token limit.") from exc
    except RagConfigurationError as exc:
        raise HTTPException(503, detail="Document RAG is unavailable.") from exc
    except Exception as exc:
        logger.warning("Document RAG query failed.")
        raise HTTPException(503, detail="Document RAG query failed.") from exc
