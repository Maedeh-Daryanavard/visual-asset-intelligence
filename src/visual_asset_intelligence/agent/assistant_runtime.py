"""Opt-in local assistant runtime; Qwen is used only for ambiguous routing."""

import os
from collections.abc import Mapping

from visual_asset_intelligence.agent.assistant_service import AssistantService
from visual_asset_intelligence.agent.catalog_planning import LLMCatalogClassifier
from visual_asset_intelligence.agent.orchestration import LLMIntentClassifier
from visual_asset_intelligence.generation.config import GenerationSettings
from visual_asset_intelligence.generation.errors import (
    GenerationConfigError,
    ProviderUnavailableError,
)
from visual_asset_intelligence.generation.qwen import MODEL_ID, PROVIDER_NAME
from visual_asset_intelligence.generation.service import GenerationService

MIN_ROUTING_RAM_GIB = 4.5


class EphemeralQwenClassifier:
    """Release Qwen after each proposal; never retain it across tool execution."""

    def __init__(self, settings: GenerationSettings):
        self._settings = settings
        if (
            settings.text.provider != PROVIDER_NAME
            or settings.text.model != MODEL_ID
            or settings.text.max_output_tokens < 48
        ):
            raise GenerationConfigError("Configure the pinned local Qwen text model.")

    def _classify(self, service, message):
        return LLMIntentClassifier(service)(message)

    def __call__(self, message):
        try:
            import psutil
        except ImportError as exc:
            raise ProviderUnavailableError("Install the vision dependencies.") from exc
        if psutil.virtual_memory().available / 1024**3 < MIN_ROUTING_RAM_GIB:
            raise ProviderUnavailableError("Insufficient RAM for Qwen routing.")
        service = GenerationService(self._settings)
        try:
            return self._classify(service, message)
        finally:
            service.close()


class EphemeralQwenCatalogClassifier(EphemeralQwenClassifier):
    """Use the same memory guard and lifecycle for catalog operation labels."""

    def _classify(self, service, message):
        return LLMCatalogClassifier(service)(message)


def create_assistant_service(
    manager,
    *,
    environ: Mapping[str, str] | None = None,
) -> AssistantService | None:
    """Build only if explicitly enabled; never load models during initialization."""
    env = os.environ if environ is None else environ
    enabled = env.get("VAI_ASSISTANT_ENABLED", "0")
    if enabled == "0":
        return None
    if enabled != "1":
        raise GenerationConfigError("VAI_ASSISTANT_ENABLED must be 0 or 1.")
    if env.get("HF_HUB_OFFLINE") != "1":
        raise GenerationConfigError("Start assistant with HF_HUB_OFFLINE=1.")
    if manager is None:
        raise GenerationConfigError("The assistant requires a vector store manager.")
    version = env.get("VAI_ASSISTANT_AESTHETIC_MODEL_VERSION", "").strip()
    if not version or len(version) > 255:
        raise GenerationConfigError("Configure the assistant aesthetic model version.")
    mode = env.get("VAI_ASSISTANT_ROUTING_MODE", "rules")
    if mode == "rules":
        classifier = None
        catalog_classifier = None
    elif mode == "qwen_fallback":
        settings = GenerationSettings.from_env(env)
        classifier = EphemeralQwenClassifier(settings)
        catalog_classifier = EphemeralQwenCatalogClassifier(settings)
    else:
        raise GenerationConfigError("Invalid assistant routing mode.")

    # Keep optional database/retrieval imports behind explicit configuration.
    from visual_asset_intelligence.agent.live_runtime import create_live_registry

    registry = create_live_registry(manager, aesthetic_model_version=version)
    return AssistantService(
        registry,
        aesthetic_model_version=version,
        routing_mode=mode,
        classifier=classifier,
        catalog_classifier=catalog_classifier,
    )
