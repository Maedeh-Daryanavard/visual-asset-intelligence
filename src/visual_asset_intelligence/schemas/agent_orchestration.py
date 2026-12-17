"""Plan-only assistant contracts and explicit execution approval."""

from typing import Literal

from pydantic import model_validator

from visual_asset_intelligence.schemas.agent_tools import (
    AssetIdentifier,
    SceneLabel,
    SearchText,
    ToolCall,
    ToolName,
    ToolResult,
    TopK,
)
from visual_asset_intelligence.schemas.structured_generation import (
    StrictStructuredModel,
)

IntentLabel = Literal[ToolName, "clarify", "unsupported"]
PlanStatus = Literal["ready_for_confirmation", "clarify", "unsupported", "unavailable"]


class AgentRequest(StrictStructuredModel):
    """User message and optional explicit UI context, never model-generated."""

    message: SearchText
    asset_id: AssetIdentifier | None = None
    top_k: TopK | None = None
    target_scene: SceneLabel | None = None


class IntentDecision(StrictStructuredModel):
    """The LLM may propose this label only, not tool arguments or actions."""

    intent: IntentLabel


class AgentPlan(StrictStructuredModel):
    status: PlanStatus
    source: Literal["policy", "explicit_rule", "llm_proposal"]
    reason: str
    rule_intent: ToolName | None = None
    model_intent: IntentLabel | None = None
    model_failed: bool = False
    tool_call: ToolCall | None = None

    @model_validator(mode="after")
    def check_call(self):
        if (self.status == "ready_for_confirmation") != (self.tool_call is not None):
            raise ValueError("Only a ready plan may contain a tool call.")
        return self


class AgentRun(StrictStructuredModel):
    plan: AgentPlan
    result: ToolResult | None = None
