"""Build and validate a separate, versioned document vector index."""

import argparse
import gc
from pathlib import Path
from time import perf_counter

from visual_asset_intelligence.rag.corpus import write_json
from visual_asset_intelligence.rag.index import (
    cache_paths,
    ensure_document_index,
    identity,
    load_vectors,
    load_verified_inputs,
    open_document_client,
    save_vectors,
)
from visual_asset_intelligence.rag.text_embeddings import (
    MiniLMEncoder,
    require_resources,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--artifact-dir", type=Path, required=True)
    parser.add_argument("--sources", type=Path, default=Path("docs/rag_sources.json"))
    parser.add_argument(
        "--questions", type=Path, default=Path("docs/rag_questions.json")
    )
    parser.add_argument("--threads", type=int, choices=range(1, 9), default=4)
    parser.add_argument("--batch-size", type=int, choices=range(1, 33), default=8)
    parser.add_argument("--allow-download", action="store_true")
    args = parser.parse_args()
    start = perf_counter()
    corpus, benchmark = load_verified_inputs(
        args.artifact_dir, args.sources, args.questions, args.root
    )
    contract = identity(corpus)
    vector_path, manifest_path = cache_paths(args.artifact_dir, contract)
    cache_hit = vector_path.exists() and manifest_path.exists()
    if vector_path.exists() != manifest_path.exists():
        raise ValueError("Incomplete embedding cache; inspect before rebuilding.")
    print("Verified document chunks:", len(contract["chunk_ids"]), flush=True)
    if not cache_hit:
        print(f"Available RAM: {require_resources():.2f} GiB", flush=True)
        encoder = MiniLMEncoder(
            allow_download=args.allow_download, threads=args.threads
        )
        try:
            matrix, audit = encoder.encode(
                [chunk["text"] for chunk in corpus["chunks"]],
                batch_size=args.batch_size,
            )
        finally:
            encoder.close()
            del encoder
            gc.collect()
        save_vectors(args.artifact_dir, contract, matrix, audit)
    matrix, audit = load_vectors(args.artifact_dir, contract)
    client = open_document_client(args.artifact_dir)
    try:
        stats = ensure_document_index(client, contract, matrix)
    finally:
        client.close()
    report = {
        "status": "passed",
        "corpus_sha256": corpus["corpus_sha256"],
        "benchmark_sha256": benchmark["benchmark_sha256"],
        "index": contract,
        "embedding_cache_hit": cache_hit,
        "shape": list(matrix.shape),
        "token_audit": audit,
        **stats,
        "elapsed_seconds": perf_counter() - start,
    }
    write_json(args.artifact_dir / "index_report.json", report)
    print("Embedding cache hit:", cache_hit)
    print("Embedding shape:", matrix.shape)
    print("Collection:", stats["collection"])
    print("Existing:", stats["existing"])
    print("Inserted:", stats["inserted"])
    print("Token audit:", audit)
    print("DOCUMENT INDEX VALIDATION PASSED")


if __name__ == "__main__":
    main()
