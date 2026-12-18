"""Bounded per-browser-session assistant state, independent of Streamlit."""

from dataclasses import dataclass, field, replace
from time import monotonic
from typing import Literal

from frontend.api_client import ApiError
from frontend.assistant_client import AssistantClient
from visual_asset_intelligence.schemas.agent_orchestration import (
    AgentPlan,
    AgentRequest,
)
from visual_asset_intelligence.schemas.agent_tools import ToolResult
from visual_asset_intelligence.schemas.document_rag import RagQuery, RagResponse

MAX_TURNS = 12

TurnStatus = Literal[
    "awaiting_confirmation",
    "clarify",
    "unsupported",
    "unavailable",
    "completed",
    "cancelled",
    "expired",
    "error",
    "outcome_unconfirmed",
]


@dataclass(frozen=True)
class Turn:
    message: str
    mode: Literal["assistant", "documents"]
    status: TurnStatus
    plan: AgentPlan | None = None
    result: ToolResult | None = None
    documents: RagResponse | None = None
    notice: str | None = None
    context: dict = field(default_factory=dict)


@dataclass(frozen=True)
class PendingApproval:
    token: str = field(repr=False)
    deadline: float
    plan_json: str


@dataclass
class AssistantSession:
    """One explicit pending approval, isolated by backend and browser session.

    The history is display-only, not a prompt, memory store or authorization
    mechanism. The pending token is never copied into a conversation turn.
    """

    backend: str
    history: list[Turn] = field(default_factory=list)
    _pending: PendingApproval | None = field(default=None, repr=False)

    @property
    def has_pending(self) -> bool:
        return self._pending is not None

    def _check_backend(self, client: AssistantClient):
        if client.backend != self.backend:
            raise ValueError("Start a fresh session for the changed backend.")

    def _append(self, turn: Turn):
        self.history.append(turn)
        self.history = self.history[-MAX_TURNS:]

    def _update_last(self, **changes):
        self.history[-1] = replace(self.history[-1], **changes)

    def expire(self, *, now: float | None = None):
        now = monotonic() if now is None else now
        if self._pending is not None and now >= self._pending.deadline:
            self._pending = None
            self._update_last(
                status="expired",
                notice="Approval expired. Request a new preview to continue.",
            )

    def remaining_seconds(self) -> int:
        self.expire()
        if self._pending is None:
            return 0
        return max(0, int(self._pending.deadline - monotonic()))

    def _require_idle(self):
        self.expire()
        if self.has_pending:
            raise ValueError("Confirm or cancel the pending plan first.")

    def preview(self, client: AssistantClient, request: AgentRequest):
        self._check_backend(client)
        self._require_idle()
        # A slow planning response must not extend the server token lifetime.
        started = monotonic()
        context = request.model_dump(
            mode="json", exclude={"message"}, exclude_none=True
        )
        try:
            preview = client.plan(request)
        except ApiError as exc:
            self._append(
                Turn(
                    request.message,
                    "assistant",
                    "error",
                    notice=str(exc),
                    context=context,
                )
            )
            return
        ready = preview.plan.status == "ready_for_confirmation"
        self._append(
            Turn(
                request.message,
                "assistant",
                "awaiting_confirmation" if ready else preview.plan.status,
                plan=preview.plan,
                context=context,
            )
        )
        if ready:
            self._pending = PendingApproval(
                token=preview.confirmation_token,
                deadline=started + preview.expires_in_seconds,
                plan_json=preview.plan.model_dump_json(),
            )
            self.expire()

    def confirm(self, client: AssistantClient):
        self._check_backend(client)
        self.expire()
        pending = self._pending
        if pending is None:
            raise ValueError("No current plan to confirm.")
        plan = AgentPlan.model_validate_json(pending.plan_json, strict=True)
        if not self.history or self.history[-1].plan != plan:
            self._pending = None
            if self.history:
                self._update_last(
                    status="error",
                    notice="The preview changed. Request a new plan.",
                )
            return
        # Clear before the HTTP call. An ambiguous timeout never permits replay.
        self._pending = None
        self._update_last(status="outcome_unconfirmed")
        try:
            run = client.execute(pending.token, plan)
        except ApiError as exc:
            self._update_last(
                notice=f"{exc} Execution was not verified. Request a new preview."
            )
            return
        self._update_last(status="completed", result=run.result)

    def cancel(self, client: AssistantClient):
        self._check_backend(client)
        self.expire()
        pending = self._pending
        if pending is None:
            raise ValueError("No current plan to cancel.")
        self._pending = None
        self._update_last(status="outcome_unconfirmed")
        try:
            client.cancel(pending.token)
        except ApiError as exc:
            self._update_last(
                notice=f"{exc} Local approval was discarded; server cancellation "
                "could not be verified."
            )
            return
        self._update_last(status="cancelled", notice="No tool was executed.")

    def query_documents(self, client: AssistantClient, request: RagQuery):
        self._check_backend(client)
        self._require_idle()
        try:
            result = client.documents(request)
        except ApiError as exc:
            self._append(Turn(request.question, "documents", "error", notice=str(exc)))
            return
        self._append(Turn(request.question, "documents", "completed", documents=result))

    def clear(self):
        self._require_idle()
        self.history.clear()


def session_for_backend(
    existing: AssistantSession | None, backend: str
) -> AssistantSession:
    """Never reuse an old approval when the configured API URL changes."""
    if existing is None or existing.backend != backend:
        return AssistantSession(backend)
    return existing
