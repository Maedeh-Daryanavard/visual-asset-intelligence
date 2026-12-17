"""Diversity and ranking-overlap metrics."""

from collections.abc import Sequence

import numpy as np


def calculate_intra_list_diversity(
    vectors: np.ndarray,
) -> float | None:
    embeddings = np.asarray(
        vectors,
        dtype=np.float64,
    )

    if embeddings.ndim != 2:
        raise ValueError("Expected a two-dimensional array")

    if embeddings.shape[1] == 0:
        raise ValueError("Empty embedding dimension")

    if not np.isfinite(embeddings).all():
        raise ValueError("Non-finite embedding values")

    if embeddings.shape[0] < 2:
        return None

    norms = np.linalg.norm(
        embeddings,
        axis=1,
        keepdims=True,
    )

    if np.any(norms == 0):
        raise ValueError("Zero-norm embeddings")

    normalized = embeddings / norms

    similarities = np.clip(
        normalized @ normalized.T,
        -1.0,
        1.0,
    )

    indices = np.triu_indices(
        len(normalized),
        k=1,
    )

    distances = 1.0 - similarities[indices]

    return float(np.mean(distances))


def calculate_top_k_overlap(
    first: Sequence[str],
    second: Sequence[str],
    k: int = 5,
) -> float:
    if k <= 0:
        raise ValueError("k must be positive")

    if len(set(first)) != len(first):
        raise ValueError("Duplicate IDs in first ranking")

    if len(set(second)) != len(second):
        raise ValueError("Duplicate IDs in second ranking")

    first_ids = set(first[:k])
    second_ids = set(second[:k])

    return len(first_ids & second_ids) / k


def calculate_jaccard_similarity(
    first: Sequence[str],
    second: Sequence[str],
    k: int = 5,
) -> float | None:
    if k <= 0:
        raise ValueError("k must be positive")

    first_ids = set(first[:k])
    second_ids = set(second[:k])

    union = first_ids | second_ids

    if not union:
        return None

    return len(first_ids & second_ids) / len(union)
