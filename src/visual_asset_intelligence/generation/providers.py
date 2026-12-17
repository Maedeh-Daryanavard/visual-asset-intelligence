"""Explicit generation adapter contracts and registration."""

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from typing import Generic, TypeVar

from pydantic import TypeAdapter

from visual_asset_intelligence.generation.config import ModelConfig
from visual_asset_intelligence.generation.image_input import ImageInput
from visual_asset_intelligence.schemas.generation import (
    ProviderKind,
    ProviderName,
    ProviderOutput,
    TextGenerationRequest,
    VisionGenerationRequest,
)


class BaseProvider(ABC):
    """Lazy model adapters should release their owned resources on close."""

    def close(self) -> None:
        """Release resources, if owned by the adapter."""


class TextProvider(BaseProvider):
    """Contract for an interchangeable text-generation adapter."""

    @abstractmethod
    def generate(
        self, request: TextGenerationRequest, *, timeout_seconds: float
    ) -> ProviderOutput:
        """Generate output; implementations must honor portable limits."""


class VisionProvider(BaseProvider):
    """Contract for an interchangeable vision-language adapter."""

    @abstractmethod
    def generate(
        self,
        request: VisionGenerationRequest,
        image: ImageInput,
        *,
        timeout_seconds: float,
    ) -> ProviderOutput:
        """Generate output conditioned on verified image bytes and a prompt."""


ProviderT = TypeVar("ProviderT", bound=BaseProvider)


@dataclass(frozen=True)
class Registration(Generic[ProviderT]):
    """Trusted application registration, not a user-controlled import path."""

    kind: ProviderKind
    factory: Callable[[ModelConfig], ProviderT]


class ProviderRegistry:
    """Register text and vision adapters explicitly by name."""

    def __init__(self) -> None:
        self._text: dict[str, Registration[TextProvider]] = {}
        self._vision: dict[str, Registration[VisionProvider]] = {}

    @staticmethod
    def _register(registry, name, kind, factory) -> None:
        name = TypeAdapter(ProviderName).validate_python(name)
        kind = TypeAdapter(ProviderKind).validate_python(kind)
        if name == "disabled":
            raise ValueError("The disabled provider name is reserved.")
        if name in registry:
            raise ValueError("Provider name is already registered for this task.")
        if not callable(factory):
            raise TypeError("Provider factory must be callable.")
        registry[name] = Registration(kind=kind, factory=factory)

    def register_text(
        self,
        name: str,
        kind: ProviderKind,
        factory: Callable[[ModelConfig], TextProvider],
    ) -> None:
        self._register(self._text, name, kind, factory)

    def register_vision(
        self,
        name: str,
        kind: ProviderKind,
        factory: Callable[[ModelConfig], VisionProvider],
    ) -> None:
        self._register(self._vision, name, kind, factory)

    def get_text(self, name: str) -> Registration[TextProvider] | None:
        return self._text.get(name)

    def get_vision(self, name: str) -> Registration[VisionProvider] | None:
        return self._vision.get(name)
