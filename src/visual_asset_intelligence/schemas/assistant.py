"""Public, bounded assistant API contracts."""

from typing import Annotated, Literal

from pydantic import Field, StringConstraints, field_validator, model_validator

from visual_asset_intelligence.schemas.agent_orchestration import AgentPlan
from visual_asset_intelligence.schemas.agent_tools import ToolName
from visual_asset_intelligence.schemas.structured_generation import (
    StrictStructuredModel,
)

RoutingMode = Literal["rules", "qwen_fallback"]
ConfirmationToken = Annotated[str, StringConstraints(pattern=r"^[a-f0-9]{64}$")]


class AssistantConfig(StrictStructuredModel):
    enabled: bool
    routing_mode: RoutingMode | None = None
    available_tools: tuple[ToolName, ...] = ()
    confirmation_ttl_seconds: int | None = None
    max_pending_plans: int | None = None
    aesthetic_model_version: str | None = None


class AssistantPreview(StrictStructuredModel):
    plan: AgentPlan
    confirmation_token: ConfirmationToken | None = None
    expires_in_seconds: Annotated[int, Field(gt=0)] | None = None

    @model_validator(mode="after")
    def check_confirmation(self):
        ready = self.plan.status == "ready_for_confirmation"
        if ready != (self.confirmation_token is not None):
            raise ValueError("A ready plan requires an approval token.")
        if ready != (self.expires_in_seconds is not None):
            raise ValueError("A ready plan requires an expiration.")
        return self


class AssistantCancel(StrictStructuredModel):
    confirmation_token: ConfirmationToken


class AssistantConfirmation(AssistantCancel):
    confirm: bool

    @field_validator("confirm")
    @classmethod
    def require_confirmation(cls, value: bool) -> bool:
        if value is not True:
            raise ValueError("Explicit confirmation is required.")
        return value


class AssistantCancelled(StrictStructuredModel):
    status: Literal["cancelled"] = "cancelled"
