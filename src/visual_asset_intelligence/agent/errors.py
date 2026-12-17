"""Safe public errors for controlled tool dispatch."""

from visual_asset_intelligence.core.exceptions import VisualAssetIntelligenceError


class ToolError(VisualAssetIntelligenceError):
    """Base error for agent tools."""


class ToolArgumentsError(ToolError):
    """A proposal is not an allowed tool or has invalid arguments."""


class ToolUnavailableError(ToolError):
    """An allowed tool is not configured in this service instance."""


class ToolExecutionError(ToolError):
    """A configured handler failed."""


class ToolResultError(ToolError):
    """The handler did not return bounded JSON evidence."""
