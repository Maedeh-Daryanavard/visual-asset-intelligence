"""Typed HTTP contracts for the local assistant and document intelligence."""

import json
from typing import TypeVar

from pydantic import BaseModel, ValidationError

from frontend.api_client import ApiClient, ApiError
from visual_asset_intelligence.agent.errors import ToolArgumentsError
from visual_asset_intelligence.agent.tool_registry import validate_tool_call
from visual_asset_intelligence.schemas.agent_orchestration import (
    AgentPlan,
    AgentRequest,
    AgentRun,
)
from visual_asset_intelligence.schemas.assistant import (
    AssistantCancel,
    AssistantCancelled,
    AssistantConfig,
    AssistantConfirmation,
    AssistantPreview,
)
from visual_asset_intelligence.schemas.document_rag import (
    RagConfig,
    RagQuery,
    RagResponse,
)

ResponseModel = TypeVar("ResponseModel", bound=BaseModel)
CONTRACT_ERROR = "The backend returned an invalid assistant response."


def decode_response(value: object, schema: type[ResponseModel]) -> ResponseModel:
    """Validate JSON as JSON, including tuples in the backend config schema."""
    try:
        if not isinstance(value, dict):
            raise ValueError("Expected an object.")
        return schema.model_validate_json(
            json.dumps(value, allow_nan=False), strict=True
        )
    except (ValueError, TypeError, RecursionError) as exc:
        # Never forward a validation exception containing a confirmation token.
        raise ApiError(CONTRACT_ERROR) from exc


def build_agent_request(
    message: str,
    *,
    asset_id: str = "",
    top_k: int | None = None,
    target_scene: str | None = None,
) -> AgentRequest:
    """Only explicit user inputs are forwarded; no inferred history or defaults."""
    return AgentRequest(
        message=message,
        asset_id=asset_id.strip() or None,
        top_k=top_k,
        target_scene=target_scene,
    )


class AssistantClient:
    """Transport only: no automatic tool calls, retries, or model loading."""

    def __init__(self, client: ApiClient):
        self.client = client

    @property
    def backend(self) -> str:
        return self.client.base_url

    def configuration(self) -> AssistantConfig:
        return decode_response(self.client.get("/assistant/config"), AssistantConfig)

    def rag_configuration(self) -> RagConfig:
        return decode_response(self.client.get("/rag/config"), RagConfig)

    def plan(self, request: AgentRequest) -> AssistantPreview:
        checked = AgentRequest.model_validate(request.model_dump(), strict=True)
        preview = decode_response(
            self.client.post(
                "/assistant/plan", checked.model_dump(mode="json", exclude_none=True)
            ),
            AssistantPreview,
        )
        if preview.plan.tool_call is not None:
            try:
                # The shared static registry validates arguments, never dispatches.
                validate_tool_call(preview.plan.tool_call)
                if preview.expires_in_seconds > 600:
                    raise ValueError("Invalid expiration.")
            except (ToolArgumentsError, ValueError) as exc:
                raise ApiError(CONTRACT_ERROR) from exc
        return preview

    def execute(self, token: str, expected_plan: AgentPlan) -> AgentRun:
        if expected_plan.tool_call is None:
            raise ApiError("Only a reviewed, ready plan may be confirmed.")
        confirmation = AssistantConfirmation(confirmation_token=token, confirm=True)
        run = decode_response(
            self.client.post(
                "/assistant/execute", confirmation.model_dump(mode="json")
            ),
            AgentRun,
        )
        if (
            run.plan != expected_plan
            or run.result is None
            or run.result.name != expected_plan.tool_call.name
        ):
            raise ApiError(CONTRACT_ERROR)
        return run

    def cancel(self, token: str) -> AssistantCancelled:
        payload = AssistantCancel(confirmation_token=token)
        return decode_response(
            self.client.post("/assistant/cancel", payload.model_dump(mode="json")),
            AssistantCancelled,
        )

    def documents(self, request: RagQuery) -> RagResponse:
        checked = RagQuery.model_validate(request.model_dump(), strict=True)
        result = decode_response(
            self.client.post("/rag/query", checked.model_dump(mode="json")),
            RagResponse,
        )
        if result.question != checked.question or result.mode != checked.mode:
            raise ApiError(CONTRACT_ERROR)
        return result


def safe_validation_message(exc: ValidationError) -> str:
    """Only field names and messages from local input validation."""
    return "; ".join(
        f"{'.'.join(map(str, item['loc']))}: {item['msg']}"
        for item in exc.errors(
            include_input=False, include_context=False, include_url=False
        )[:4]
    )
