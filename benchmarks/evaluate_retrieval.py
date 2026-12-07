"""Evaluate vector retrieval correctness and latency."""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from visual_asset_intelligence.database.qdrant_store import (
    QdrantVectorStore,
)
from visual_asset_intelligence.retrieval.visual_search import (
    VisualSearchEngine,
)
from visual_asset_intelligence.schemas.retrieval import SearchRequest


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
    )

    parser.add_argument(
        "--num-queries",
        type=int,
        default=20,
    )

    args = parser.parse_args()

    if args.top_k <= 0 or args.num_queries <= 0:
        parser.error("Arguments must be positive.")

    directory = Path("outputs/embeddings")

    vectors = np.load(
        directory / "vectors.npy",
        allow_pickle=False,
    )

    metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))

    if len(metadata) < 2:
        raise ValueError("At least two indexed assets are required.")

    if vectors.shape[0] != len(metadata):
        raise ValueError("Vectors and metadata do not match.")

    top_k = min(
        args.top_k,
        len(metadata) - 1,
        100,
    )

    store = QdrantVectorStore()
    engine = VisualSearchEngine(store)

    latencies = []
    recalls = []

    try:
        if store.count() != len(metadata):
            raise ValueError("Database and embedding dataset do not match.")

        rng = np.random.default_rng(42)

        indices = rng.choice(
            len(metadata),
            size=min(args.num_queries, len(metadata)),
            replace=False,
        )

        for index in indices:
            asset_id = metadata[index]["asset_id"]

            similarities = vectors @ vectors[index]
            similarities[index] = -np.inf

            expected_indices = np.argsort(-similarities)[:top_k]

            expected_ids = {metadata[i]["asset_id"] for i in expected_indices}

            request = SearchRequest(
                asset_id=asset_id,
                top_k=top_k,
                exclude_self=True,
            )

            start = time.perf_counter()

            response = engine.search(request)

            elapsed = time.perf_counter() - start

            latencies.append(elapsed)

            retrieved_ids = {result.asset_id for result in response.results}

            recall = len(expected_ids & retrieved_ids) / top_k

            recalls.append(recall)

    finally:
        store.close()

    latency_ms = np.asarray(latencies) * 1000

    results = {
        "num_assets": len(metadata),
        "num_queries": len(latencies),
        "top_k": top_k,
        "recall_at_k_vs_exact": float(np.mean(recalls)),
        "mean_latency_ms": float(latency_ms.mean()),
        "p95_latency_ms": float(np.percentile(latency_ms, 95)),
        "queries_per_second": (len(latencies) / sum(latencies)),
    }

    output = Path("outputs/retrieval_evaluation.json")

    output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    output.write_text(
        json.dumps(results, indent=2),
        encoding="utf-8",
    )

    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
