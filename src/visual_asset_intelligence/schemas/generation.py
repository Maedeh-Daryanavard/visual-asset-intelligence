"""Bounded generation contracts shared by local, cloud and mock adapters."""

from typing import Annotated, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    FiniteFloat,
    JsonValue,
    StringConstraints,
    model_validator,
)

GenerationTask = Literal["text", "vision"]
ProviderKind = Literal["mock", "local", "cloud"]
OutputFormat = Literal["text", "json"]
ProviderName = Annotated[str, StringConstraints(pattern=r"^[a-z][a-z0-9_-]{0,39}$")]
ModelName = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=200)
]
Prompt = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=4096)
]
MAX_CONVERSATION_CHARACTERS = 16_384
MAX_RESPONSE_CHARACTERS = 32_768
MAX_OUTPUT_TOKENS = 1024


class GenerationOptions(BaseModel):
    """Portable generation controls; adapters translate them to their runtimes."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    max_output_tokens: int = Field(default=128, ge=1, le=MAX_OUTPUT_TOKENS)
    temperature: FiniteFloat = Field(default=0.0, ge=0.0, le=1.0)
    output_format: OutputFormat = "text"


class ChatMessage(BaseModel):
    """One bounded message, without tool execution authority."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    role: Literal["system", "user", "assistant"]
    content: Prompt


class TextGenerationRequest(BaseModel):
    """A text-only generation request."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    messages: tuple[ChatMessage, ...] = Field(min_length=1, max_length=16)
    options: GenerationOptions = Field(default_factory=GenerationOptions)

    @model_validator(mode="after")
    def validate_conversation(self):
        if self.messages[-1].role != "user":
            raise ValueError("The final message must be a user message.")
        if any(message.role == "system" for message in self.messages[1:]):
            raise ValueError("A system message is allowed only at the beginning.")
        if sum(len(message.content) for message in self.messages) > (
            MAX_CONVERSATION_CHARACTERS
        ):
            raise ValueError("Conversation exceeds the character limit.")
        return self


class VisionGenerationRequest(BaseModel):
    """A prompt for one independently validated in-memory image."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    prompt: Prompt
    options: GenerationOptions = Field(default_factory=GenerationOptions)


class TokenUsage(BaseModel):
    """Optional measured counts; None means the provider does not report them."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)


class ProviderOutput(BaseModel):
    """Untrusted output returned by an adapter before service validation."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    text: str = Field(min_length=1, max_length=MAX_RESPONSE_CHARACTERS)
    usage: TokenUsage = Field(default_factory=TokenUsage)


class GenerationProvenance(BaseModel):
    """Identify the actual provider category and requested model."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    task: GenerationTask
    provider: ProviderName
    model: ModelName
    kind: ProviderKind

    @property
    def is_mock(self) -> bool:
        return self.kind == "mock"


class GenerationResponse(BaseModel):
    """Validated response from the generation service, including provenance."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    provenance: GenerationProvenance
    text: str = Field(min_length=1, max_length=MAX_RESPONSE_CHARACTERS)
    structured: dict[str, JsonValue] | None = None
    usage: TokenUsage = Field(default_factory=TokenUsage)
    elapsed_ms: FiniteFloat = Field(ge=0)


class ProviderStatus(BaseModel):
    """Registration status only, not a claim about model runtime readiness."""

    task: GenerationTask
    provider: ProviderName
    model: ModelName | None = None
    kind: ProviderKind | None = None
    status: Literal["disabled", "adapter_unavailable", "cloud_blocked", "registered"]
    max_output_tokens: int = Field(ge=1, le=MAX_OUTPUT_TOKENS)
    timeout_seconds: FiniteFloat = Field(gt=0)


class GenerationConfigResponse(BaseModel):
    """Non-sensitive configuration; never contains credentials or prompts."""

    cloud_allowed: bool
    max_concurrent_requests: Literal[1] = 1
    text: ProviderStatus
    vision: ProviderStatus
