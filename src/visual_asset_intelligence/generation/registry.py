"""Default application registry. Real adapters initialize only on first use."""

from visual_asset_intelligence.generation.config import ModelConfig
from visual_asset_intelligence.generation.mock import default_registry as mock_registry
from visual_asset_intelligence.generation.providers import ProviderRegistry
from visual_asset_intelligence.generation.qwen import (
    PROVIDER_NAME as QWEN_PROVIDER_NAME,
)
from visual_asset_intelligence.generation.qwen import (
    QwenTextProvider,
)
from visual_asset_intelligence.generation.qwen import (
    resolve_snapshot as resolve_qwen_snapshot,
)
from visual_asset_intelligence.generation.smolvlm import (
    PROVIDER_NAME,
    SmolVLMProvider,
    resolve_snapshot,
)


def _smolvlm_factory(config: ModelConfig) -> SmolVLMProvider:
    # Only the explicit pilot/download command may access the model hub.
    return SmolVLMProvider(
        config, resolve_snapshot(model_id=config.model, allow_download=False)
    )


def _qwen_factory(config: ModelConfig) -> QwenTextProvider:
    return QwenTextProvider(
        config, resolve_qwen_snapshot(model_id=config.model, allow_download=False)
    )


def default_registry() -> ProviderRegistry:
    registry = mock_registry()
    registry.register_text(QWEN_PROVIDER_NAME, "local", _qwen_factory)
    registry.register_vision(PROVIDER_NAME, "local", _smolvlm_factory)
    return registry
