"""Local sequential retrieval and generation, without SQL or image tools."""

import gc

from visual_asset_intelligence.generation.config import (
    GenerationSettings,
    ModelConfig,
)
from visual_asset_intelligence.generation.providers import ProviderRegistry
from visual_asset_intelligence.generation.qwen import (
    MIN_AVAILABLE_GIB,
    MODEL_ID,
    MODEL_REVISION,
    PROVIDER_NAME,
    QwenTextProvider,
    resolve_snapshot,
)
from visual_asset_intelligence.generation.service import GenerationService
from visual_asset_intelligence.rag.grounding import (
    TOP_K,
    EvidenceSelection,
    make_passages,
    validate_question,
)
from visual_asset_intelligence.rag.index import (
    dense_rank,
    identity,
    inspect_collection,
    load_vectors,
    open_document_client,
)
from visual_asset_intelligence.rag.retrieval import BM25, reciprocal_rank_fusion
from visual_asset_intelligence.rag.text_embeddings import MiniLMEncoder


def prepare_contexts(corpus, artifact_dir, questions, *, threads=4, batch_size=8):
    """Retrieve actual corpus evidence; never read evaluation ranking reports."""
    questions = [validate_question(question) for question in questions]
    contract = identity(corpus)
    matrix, _ = load_vectors(artifact_dir, contract)
    encoder = MiniLMEncoder(threads=threads)
    try:
        queries, audit = encoder.encode(questions, batch_size=batch_size)
    finally:
        encoder.close()
        del encoder
        gc.collect()
    lexical = BM25(corpus["chunks"])
    contexts = []
    client = open_document_client(artifact_dir)
    try:
        inspect_collection(client, contract, matrix)
        for question, query in zip(questions, queries, strict=True):
            ranking = reciprocal_rank_fusion(
                lexical.search(question), dense_rank(client, contract, query, matrix)
            )[:TOP_K]
            contexts.append(
                {
                    "ranking": ranking,
                    "passages": make_passages(corpus, ranking),
                }
            )
    finally:
        client.close()
    return contexts, audit, contract["index_sha256"]


class LocalEvidenceSelector:
    """Reuse the pinned local Qwen service only after the encoder has closed."""

    def __init__(self, *, threads=4, timeout=120):
        import psutil
        import torch

        if type(threads) is not int or not 1 <= threads <= 8:
            raise ValueError("Invalid thread count.")
        if not 0 < timeout <= 600:
            raise ValueError("Invalid generation timeout.")
        available = psutil.virtual_memory().available / 1024**3
        if available < MIN_AVAILABLE_GIB + 0.5:
            raise RuntimeError("Less than 4.5 GiB RAM available. Close other apps.")
        torch.set_num_threads(threads)
        snapshot = resolve_snapshot(allow_download=False)
        registry = ProviderRegistry()
        registry.register_text(
            PROVIDER_NAME, "local", lambda config: QwenTextProvider(config, snapshot)
        )
        self.service = GenerationService(
            GenerationSettings(
                text=ModelConfig(
                    provider=PROVIDER_NAME,
                    model=MODEL_ID,
                    max_output_tokens=48,
                    timeout_seconds=timeout,
                ),
                allow_cloud=False,
            ),
            registry,
        )
        self.provenance = {
            "provider": PROVIDER_NAME,
            "model": MODEL_ID,
            "revision": MODEL_REVISION,
            "device": "cpu",
            "threads": threads,
            "initial_available_ram_gib": available,
            "torch_version": torch.__version__,
        }

    def __call__(self, request):
        result = self.service.generate_typed_text(
            request, EvidenceSelection, allow_single_json_fence=True
        )
        return {
            "evidence_id": result.payload.evidence_id,
            "envelope": result.envelope,
            "usage": result.response.usage.model_dump(mode="json"),
            "elapsed_ms": result.response.elapsed_ms,
        }

    def close(self):
        self.service.close()
