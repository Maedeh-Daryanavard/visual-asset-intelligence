"""Bounded, lazy dispatch with one active adapter and explicit provenance."""

import json
import re
from threading import Lock
from time import perf_counter

from pydantic import ValidationError

from visual_asset_intelligence.generation.config import (
    GenerationSettings,
    ModelConfig,
)
from visual_asset_intelligence.generation.errors import (
    CloudProviderDisabledError,
    GenerationBusyError,
    GenerationDisabledError,
    GenerationError,
    GenerationLimitError,
    InvalidProviderOutputError,
    ProviderExecutionError,
    ProviderTimeoutError,
    ProviderUnavailableError,
)
from visual_asset_intelligence.generation.image_input import ImageInput
from visual_asset_intelligence.generation.providers import (
    BaseProvider,
    ProviderRegistry,
    TextProvider,
    VisionProvider,
)
from visual_asset_intelligence.generation.registry import default_registry
from visual_asset_intelligence.schemas.generation import (
    GenerationConfigResponse,
    GenerationProvenance,
    GenerationResponse,
    GenerationTask,
    ProviderOutput,
    ProviderStatus,
    TextGenerationRequest,
    VisionGenerationRequest,
)
from visual_asset_intelligence.schemas.structured_generation import (
    PayloadT,
    StrictStructuredModel,
    TypedGenerationResult,
)

_SINGLE_JSON_FENCE = re.compile(
    r"\s*```(?:json)?[ \t]*\r?\n(.*?)\r?\n```[ \t]*\s*",
    re.IGNORECASE | re.DOTALL,
)


def _reject_constant(_value):
    raise ValueError("Non-finite JSON numbers are not allowed.")


def _unique_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON keys are not allowed.")
        result[key] = value
    return result


def _parse_object(text):
    """Accept an exact JSON object, not prose, arrays, or duplicate keys."""
    try:
        value = json.loads(
            text,
            parse_constant=_reject_constant,
            object_pairs_hook=_unique_pairs,
        )
        if not isinstance(value, dict):
            raise ValueError("A JSON object is required.")
        # JSON may parse a very large exponent into infinity.
        json.dumps(value, allow_nan=False)
        return value
    except (ValueError, RecursionError, OverflowError) as exc:
        raise InvalidProviderOutputError(
            "Provider did not return a valid JSON object."
        ) from exc


def _parse_with_single_fence(text):
    """Accept an exact object or one complete JSON fence; never repair text."""
    try:
        return _parse_object(text)
    except InvalidProviderOutputError:
        match = _SINGLE_JSON_FENCE.fullmatch(text)
        if match is None:
            raise
        return _parse_object(match.group(1))


class GenerationService:
    """Dispatch bounded requests without loading a model at service creation.

    One request and one generation adapter may be active at a time per
    instance. Reusing the same task retains the adapter; switching tasks
    closes it first. Adapter implementations are responsible for honoring
    their timeouts and releasing owned resources.
    """

    def __init__(
        self,
        settings: GenerationSettings,
        registry: ProviderRegistry | None = None,
    ):
        self.settings = settings
        self.registry = registry if registry is not None else default_registry()
        self._lock = Lock()
        self._active: BaseProvider | None = None
        self._active_task: GenerationTask | None = None

    def _selection(self, task: GenerationTask):
        config = self.settings.text if task == "text" else self.settings.vision
        registration = (
            self.registry.get_text(config.provider)
            if task == "text"
            else self.registry.get_vision(config.provider)
        )
        return config, registration

    def _status(self, task: GenerationTask) -> ProviderStatus:
        config, registration = self._selection(task)
        if config.provider == "disabled":
            state = "disabled"
        elif registration is None:
            state = "adapter_unavailable"
        elif registration.kind == "cloud" and not self.settings.allow_cloud:
            state = "cloud_blocked"
        else:
            state = "registered"
        return ProviderStatus(
            task=task,
            provider=config.provider,
            model=config.model,
            kind=registration.kind if registration else None,
            status=state,
            max_output_tokens=config.max_output_tokens,
            timeout_seconds=config.timeout_seconds,
        )

    def configuration(self) -> GenerationConfigResponse:
        """Report registration status without initializing or calling adapters."""
        return GenerationConfigResponse(
            cloud_allowed=self.settings.allow_cloud,
            text=self._status("text"),
            vision=self._status("vision"),
        )

    def _close_active(self) -> None:
        if self._active is not None:
            self._active_task = None
            try:
                self._active.close()
            except Exception as exc:
                # Keep the reference; do not load another model alongside a
                # provider that failed to release its resources.
                raise ProviderExecutionError("Provider cleanup failed.") from exc
            self._active = None
            self._active_task = None

    def close(self) -> None:
        """Wait for an active request and release the owned adapter."""
        with self._lock:
            self._close_active()

    def _dispatch(
        self,
        task: GenerationTask,
        request: TextGenerationRequest | VisionGenerationRequest,
        image: ImageInput | None = None,
        *,
        allow_single_json_fence: bool = False,
    ) -> GenerationResponse:
        if not self._lock.acquire(blocking=False):
            raise GenerationBusyError("Another generation request is running.")
        try:
            return self._generate(
                task,
                request,
                image,
                allow_single_json_fence=allow_single_json_fence,
            )
        finally:
            self._lock.release()

    def _generate(self, task, request, image, *, allow_single_json_fence=False):
        config, registration = self._selection(task)
        if config.provider == "disabled":
            raise GenerationDisabledError("Generation is disabled for this task.")
        if registration is None:
            raise ProviderUnavailableError("The selected adapter is not registered.")
        if registration.kind == "cloud" and not self.settings.allow_cloud:
            raise CloudProviderDisabledError("Cloud generation is not enabled.")
        if request.options.max_output_tokens > config.max_output_tokens:
            raise GenerationLimitError("Requested output exceeds the token limit.")

        started = perf_counter()
        if self._active_task != task:
            self._close_active()
            try:
                provider = registration.factory(config)
            except TimeoutError as exc:
                raise ProviderTimeoutError(
                    "Provider initialization timed out."
                ) from exc
            except Exception as exc:
                raise ProviderExecutionError("Provider initialization failed.") from exc
            expected = TextProvider if task == "text" else VisionProvider
            if not isinstance(provider, expected):
                if isinstance(provider, BaseProvider):
                    self._active = provider
                    self._close_active()
                raise ProviderExecutionError(
                    "Provider factory returned the wrong type."
                )
            self._active = provider
            self._active_task = task

        try:
            if task == "text":
                raw = self._active.generate(
                    request, timeout_seconds=config.timeout_seconds
                )
            else:
                raw = self._active.generate(
                    request, image, timeout_seconds=config.timeout_seconds
                )
        except TimeoutError as exc:
            raise ProviderTimeoutError("Model inference timed out.") from exc
        except GenerationError:
            raise
        except Exception as exc:
            raise ProviderExecutionError("Model inference failed.") from exc

        return self._validate_output(
            raw,
            task,
            config,
            registration.kind,
            request,
            started,
            allow_single_json_fence=allow_single_json_fence,
        )

    @staticmethod
    def _validate_output(
        raw,
        task,
        config: ModelConfig,
        kind,
        request,
        started,
        *,
        allow_single_json_fence=False,
    ):
        try:
            output = ProviderOutput.model_validate(raw)
            if not output.text.strip():
                raise ValueError("Empty provider response.")
            tokens = output.usage.output_tokens
            if tokens is not None and tokens > request.options.max_output_tokens:
                raise GenerationLimitError(
                    "Provider exceeded the requested token limit."
                )
            parser = (
                _parse_with_single_fence if allow_single_json_fence else _parse_object
            )
            structured = (
                parser(output.text) if request.options.output_format == "json" else None
            )
            return GenerationResponse(
                provenance=GenerationProvenance(
                    task=task, provider=config.provider, model=config.model, kind=kind
                ),
                text=output.text,
                structured=structured,
                usage=output.usage,
                elapsed_ms=(perf_counter() - started) * 1000,
            )
        except (ValidationError, ValueError) as exc:
            raise InvalidProviderOutputError("Invalid provider response.") from exc

    def generate_text(self, request: TextGenerationRequest) -> GenerationResponse:
        if not isinstance(request, TextGenerationRequest):
            raise TypeError("Text generation requires a TextGenerationRequest.")
        return self._dispatch("text", request)

    def generate_typed_text(
        self,
        request: TextGenerationRequest,
        schema: type[PayloadT],
        *,
        allow_single_json_fence: bool = False,
    ) -> TypedGenerationResult[PayloadT]:
        """Validate an explicit caller-owned schema; never execute model output.

        The schema is a trusted application class, not supplied by an LLM or
        HTTP caller. JSON prompting is separate from semantic validation.
        Strict JSON remains the default. Only an explicit typed call may
        opt into one complete Markdown fence, preserving the original text.
        """
        if not isinstance(request, TextGenerationRequest):
            raise TypeError("Typed text generation requires a TextGenerationRequest.")
        if request.options.output_format != "json":
            raise ValueError("Typed text generation requires JSON output mode.")
        if not isinstance(schema, type) or not issubclass(
            schema, StrictStructuredModel
        ):
            raise TypeError("Use a trusted StrictStructuredModel subclass.")
        if schema.model_config.get("extra") != "forbid":
            raise TypeError("Structured result schemas must forbid extra fields.")

        response = self._dispatch(
            "text", request, allow_single_json_fence=allow_single_json_fence
        )
        try:
            payload = schema.model_validate(response.structured, strict=True)
        except ValidationError as exc:
            raise InvalidProviderOutputError(
                "Generated JSON does not match the required result schema."
            ) from exc
        return TypedGenerationResult(
            payload=payload,
            response=response,
            envelope=(
                "single_json_fence"
                if _SINGLE_JSON_FENCE.fullmatch(response.text)
                else "strict_object"
            ),
        )

    def generate_vision(
        self, request: VisionGenerationRequest, image: ImageInput
    ) -> GenerationResponse:
        if not isinstance(request, VisionGenerationRequest):
            raise TypeError("Vision generation requires a VisionGenerationRequest.")
        if not isinstance(image, ImageInput):
            raise TypeError("Vision generation requires a validated ImageInput.")
        return self._dispatch("vision", request, image)
