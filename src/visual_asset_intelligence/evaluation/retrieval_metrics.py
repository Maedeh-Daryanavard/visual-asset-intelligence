"""Ranking metrics for retrieval and recommendation evaluation."""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class RetrievalMetrics:
    k: int
    returned_count: int
    relevant_count: int
    relevant_retrieved: int
    precision: float
    recall: float | None
    ndcg: float | None
    mrr: float
    hit_rate: float


def calculate_retrieval_metrics(
    ranked_ids: Sequence[str],
    relevance: Mapping[str, float],
    k: int = 5,
    relevance_threshold: float = 1.0,
) -> RetrievalMetrics:
    if k <= 0:
        raise ValueError("k must be positive")

    if len(set(ranked_ids)) != len(ranked_ids):
        raise ValueError("Duplicate ranked asset IDs")

    if not math.isfinite(relevance_threshold) or relevance_threshold <= 0:
        raise ValueError("Invalid relevance threshold")

    for grade in relevance.values():
        if not math.isfinite(grade) or not 0 <= grade <= 3:
            raise ValueError("Relevance grades must be in [0, 3]")

    selected = list(ranked_ids[:k])

    relevant_ids = {
        asset_id
        for asset_id, grade in relevance.items()
        if grade >= relevance_threshold
    }

    retrieved_relevant = sum(asset_id in relevant_ids for asset_id in selected)

    precision = retrieved_relevant / k

    recall = retrieved_relevant / len(relevant_ids) if relevant_ids else None

    def dcg(grades):
        return sum(
            (2**grade - 1) / math.log2(rank + 2) for rank, grade in enumerate(grades)
        )

    actual_grades = [relevance.get(asset_id, 0.0) for asset_id in selected]

    ideal_grades = sorted(
        relevance.values(),
        reverse=True,
    )[:k]

    ideal_dcg = dcg(ideal_grades)

    ndcg = dcg(actual_grades) / ideal_dcg if ideal_dcg > 0 else None

    reciprocal_rank = next(
        (
            1.0 / rank
            for rank, asset_id in enumerate(selected, start=1)
            if asset_id in relevant_ids
        ),
        0.0,
    )

    return RetrievalMetrics(
        k=k,
        returned_count=len(selected),
        relevant_count=len(relevant_ids),
        relevant_retrieved=retrieved_relevant,
        precision=precision,
        recall=recall,
        ndcg=ndcg,
        mrr=reciprocal_rank,
        hit_rate=float(retrieved_relevant > 0),
    )
