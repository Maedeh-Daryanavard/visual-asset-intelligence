"""Process-local, single-use approvals for bounded read-only assistant plans."""

import secrets
from collections.abc import Callable
from threading import Lock
from time import monotonic

from visual_asset_intelligence.agent.orchestration import (
    AgentOrchestrator,
    explicit_intents,
)
from visual_asset_intelligence.agent.tool_registry import ToolRegistry
from visual_asset_intelligence.schemas.agent_orchestration import (
    AgentPlan,
    AgentRequest,
    AgentRun,
    IntentDecision,
)
from visual_asset_intelligence.schemas.assistant import (
    AssistantCancel,
    AssistantConfig,
    AssistantConfirmation,
    AssistantPreview,
    RoutingMode,
)
from visual_asset_intelligence.schemas.catalog_query import CatalogIntentDecision

CONFIRMATION_TTL_SECONDS = 120
MAX_PENDING_PLANS = 32


class AssistantBusyError(RuntimeError):
    """The assistant already has an active planning or execution request."""


class PendingPlanCapacityError(RuntimeError):
    """The bounded pending-plan store is full."""


class InvalidConfirmationError(RuntimeError):
    """The token is unknown, expired, cancelled or already consumed."""


class PendingPlanStore:
    """Hold only serialized server-generated plans; no persistent approval store."""

    def __init__(
        self,
        *,
        ttl_seconds=CONFIRMATION_TTL_SECONDS,
        max_pending=MAX_PENDING_PLANS,
        clock=monotonic,
    ):
        if not isinstance(ttl_seconds, int) or not 1 <= ttl_seconds <= 600:
            raise ValueError("Invalid approval lifetime.")
        if not isinstance(max_pending, int) or not 1 <= max_pending <= 128:
            raise ValueError("Invalid pending plan capacity.")
        self.ttl_seconds = ttl_seconds
        self.max_pending = max_pending
        self._clock = clock
        self._lock = Lock()
        self._pending: dict[str, tuple[float, str]] = {}

    def _expire(self, now):
        for token, (deadline, _) in list(self._pending.items()):
            if now >= deadline:
                del self._pending[token]

    def issue(self, plan: AgentPlan) -> str:
        serialized = plan.model_dump_json()
        checked = AgentPlan.model_validate_json(serialized, strict=True)
        if checked.status != "ready_for_confirmation" or checked.tool_call is None:
            raise ValueError("Cannot issue approval for a non-ready plan.")
        with self._lock:
            now = self._clock()
            self._expire(now)
            if len(self._pending) >= self.max_pending:
                raise PendingPlanCapacityError("Too many pending confirmations.")
            token = secrets.token_hex(32)
            while token in self._pending:
                token = secrets.token_hex(32)
            self._pending[token] = (now + self.ttl_seconds, serialized)
            return token

    def take(self, token: str) -> AgentPlan:
        """Atomically consume before dispatch. A failed operation is not replayable."""
        with self._lock:
            self._expire(self._clock())
            entry = self._pending.pop(token, None)
        if entry is None:
            raise InvalidConfirmationError("Confirmation is unavailable.")
        return AgentPlan.model_validate_json(entry[1], strict=True)

    def cancel(self, token: str) -> None:
        self.take(token)

    def clear(self) -> None:
        with self._lock:
            self._pending.clear()


class AssistantService:
    """One local trusted catalog; no client-supplied tool call or plan execution."""

    def __init__(
        self,
        registry: ToolRegistry,
        *,
        aesthetic_model_version: str,
        routing_mode: RoutingMode = "rules",
        classifier: Callable[[str], IntentDecision] | None = None,
        catalog_classifier: Callable[[str], CatalogIntentDecision] | None = None,
        pending: PendingPlanStore | None = None,
    ):
        if routing_mode not in ("rules", "qwen_fallback"):
            raise ValueError("Unsupported assistant routing mode.")
        if (routing_mode == "qwen_fallback") != (classifier is not None):
            raise ValueError("Routing mode and classifier must agree.")
        if catalog_classifier is not None and routing_mode != "qwen_fallback":
            raise ValueError("Catalog classifier requires qwen_fallback mode.")
        self._registry = registry
        self._rules = AgentOrchestrator(registry)
        self._fallback = (
            AgentOrchestrator(
                registry, classifier, catalog_classifier=catalog_classifier
            )
            if classifier is not None
            else None
        )
        self._pending = pending if pending is not None else PendingPlanStore()
        self._operation = Lock()
        self._config = AssistantConfig(
            enabled=True,
            routing_mode=routing_mode,
            available_tools=registry.available_names,
            confirmation_ttl_seconds=self._pending.ttl_seconds,
            max_pending_plans=self._pending.max_pending,
            aesthetic_model_version=aesthetic_model_version,
        )

    def configuration(self) -> AssistantConfig:
        return self._config

    def preview(self, request: AgentRequest) -> AssistantPreview:
        request = AgentRequest.model_validate(request.model_dump(), strict=True)
        if not self._operation.acquire(blocking=False):
            raise AssistantBusyError("Assistant is busy.")
        try:
            # Explicit intentions do not require loading Qwen. The orchestrator
            # still enforces its early policies for all requests.
            planner = self._rules
            if self._fallback is not None and not explicit_intents(request.message):
                planner = self._fallback
            plan = planner.plan(request)
            if plan.tool_call is None:
                return AssistantPreview(plan=plan)
            return AssistantPreview(
                plan=plan,
                confirmation_token=self._pending.issue(plan),
                expires_in_seconds=self._pending.ttl_seconds,
            )
        finally:
            self._operation.release()

    def execute(self, confirmation: AssistantConfirmation) -> AgentRun:
        # Repeat validation for non-HTTP callers and constructed Pydantic objects.
        confirmation = AssistantConfirmation.model_validate(
            confirmation.model_dump(), strict=True
        )
        if not self._operation.acquire(blocking=False):
            raise AssistantBusyError("Assistant is busy.")
        try:
            plan = self._pending.take(confirmation.confirmation_token)
            # Same immutable serialized proposal, not a second model decision.
            if plan.tool_call is None:
                raise InvalidConfirmationError("Confirmation has no tool call.")
            result = self._registry.execute(plan.tool_call)
            return AgentRun(plan=plan, result=result)
        finally:
            self._operation.release()

    def cancel(self, request: AssistantCancel) -> None:
        request = AssistantCancel.model_validate(request.model_dump(), strict=True)
        self._pending.cancel(request.confirmation_token)

    def close(self) -> None:
        with self._operation:
            self._pending.clear()
