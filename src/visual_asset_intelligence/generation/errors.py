"""Domain errors with safe, bounded public messages."""

from visual_asset_intelligence.core.exceptions import VisualAssetIntelligenceError


class GenerationError(VisualAssetIntelligenceError):
    """Base error for generation operations."""


class GenerationConfigError(GenerationError):
    """Invalid generation configuration."""


class GenerationDisabledError(GenerationError):
    """The selected generation task is disabled."""


class ProviderUnavailableError(GenerationError):
    """The requested provider adapter has not been registered."""


class CloudProviderDisabledError(GenerationError):
    """External generation has not been explicitly enabled."""


class GenerationBusyError(GenerationError):
    """The service is already running a generation request."""


class GenerationLimitError(GenerationError):
    """A request or response exceeds configured resource limits."""


class InvalidImageInputError(GenerationError, ValueError):
    """An uploaded image is invalid or exceeds safe limits."""


class InvalidProviderOutputError(GenerationError):
    """A provider returned malformed or unexpected output."""


class ProviderExecutionError(GenerationError):
    """A provider failed to initialize, execute or release resources."""


class ProviderTimeoutError(GenerationError):
    """The adapter reported a timeout."""
