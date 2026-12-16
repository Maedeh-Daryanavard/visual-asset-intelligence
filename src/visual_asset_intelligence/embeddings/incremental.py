"""Incremental embedding extraction with persistent caching."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np

from visual_asset_intelligence.embeddings.cache import (
    EmbeddingCache,
    validate_vector,
)
from visual_asset_intelligence.embeddings.pipeline import (
    extract_embeddings,
)
from visual_asset_intelligence.embeddings.protocols import ImageEmbedder
from visual_asset_intelligence.schemas.embedding import EmbeddingMetadata
from visual_asset_intelligence.schemas.image import ImageMetadata


@dataclass(frozen=True)
class ExtractionStats:
    total_assets: int
    cache_hits: int
    cache_misses: int
    extracted: int
    elapsed_seconds: float


def extract_incrementally(
    assets: list[ImageMetadata],
    embedder: ImageEmbedder,
    cache: EmbeddingCache,
    *,
    batch_size: int = 4,
) -> tuple[
    np.ndarray,
    list[EmbeddingMetadata],
    ExtractionStats,
]:
    """Reuse cached embeddings and extract only missing vectors."""
    started = perf_counter()

    if batch_size <= 0:
        raise ValueError("Batch size must be positive.")

    if not assets:
        raise ValueError("No assets provided.")

    if cache.dimension != embedder.embedding_dim:
        raise ValueError("Cache dimension mismatch.")

    asset_ids = [asset.asset_id for asset in assets]

    if len(asset_ids) != len(set(asset_ids)):
        raise ValueError("Duplicate asset IDs.")

    resolved = {}
    missing = []

    for asset in assets:
        cached = cache.get(asset.asset_id)

        if cached is None:
            missing.append(asset)
        else:
            resolved[asset.asset_id] = cached

    hits = len(resolved)

    print(f"Total assets: {len(assets)}")
    print(f"Cache hits: {hits}")
    print(f"Cache misses: {len(missing)}")

    for start in range(0, len(missing), batch_size):
        batch = missing[start : start + batch_size]

        vectors, metadata = extract_embeddings(
            batch,
            embedder,
            batch_size=batch_size,
        )

        for asset, vector, record in zip(
            batch,
            vectors,
            metadata,
            strict=True,
        ):
            vector = validate_vector(
                vector,
                embedder.embedding_dim,
            )

            timestamp = record.extracted_at.isoformat()

            cache.put(
                asset.asset_id,
                vector,
                timestamp,
            )

            resolved[asset.asset_id] = (
                vector,
                timestamp,
            )

        print(
            f"Completed: {len(resolved)}/{len(assets)}",
            flush=True,
        )

    ordered_vectors = []
    ordered_metadata = []

    for index, asset in enumerate(assets):
        vector, timestamp = resolved[asset.asset_id]

        ordered_vectors.append(vector)

        ordered_metadata.append(
            EmbeddingMetadata(
                asset_id=asset.asset_id,
                filename=asset.filename,
                file_path=asset.file_path,
                model_name=embedder.model_name,
                embedding_dim=embedder.embedding_dim,
                normalized=True,
                vector_index=index,
                extracted_at=timestamp,
            )
        )

    stats = ExtractionStats(
        total_assets=len(assets),
        cache_hits=hits,
        cache_misses=len(missing),
        extracted=len(missing),
        elapsed_seconds=perf_counter() - started,
    )

    return (
        np.stack(ordered_vectors),
        ordered_metadata,
        stats,
    )
