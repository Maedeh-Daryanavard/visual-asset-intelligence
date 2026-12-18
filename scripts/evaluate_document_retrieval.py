"""Compare lexical, dense and hybrid document retrieval against authored anchors."""

import argparse
import gc
from pathlib import Path
from time import perf_counter

from visual_asset_intelligence.rag.corpus import write_json
from visual_asset_intelligence.rag.index import (
    dense_rank,
    identity,
    inspect_collection,
    load_vectors,
    load_verified_inputs,
    open_document_client,
)
from visual_asset_intelligence.rag.retrieval import (
    BM25,
    evaluate_rankings,
    reciprocal_rank_fusion,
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
    parser.add_argument("--lexical-only", action="store_true")
    args = parser.parse_args()
    start = perf_counter()
    corpus, benchmark = load_verified_inputs(
        args.artifact_dir, args.sources, args.questions, args.root
    )
    cases = benchmark["questions"]
    lexical = BM25(corpus["chunks"])
    rankings = {
        "bm25": {case["id"]: lexical.search(case["question"]) for case in cases}
    }
    contract = identity(corpus)
    audit = None
    if not args.lexical_only:
        matrix, _ = load_vectors(args.artifact_dir, contract)
        print(f"Available RAM: {require_resources():.2f} GiB", flush=True)
        encoder = MiniLMEncoder(threads=args.threads)
        try:
            queries, audit = encoder.encode(
                [case["question"] for case in cases], batch_size=args.batch_size
            )
        finally:
            encoder.close()
            del encoder
            gc.collect()
        client = open_document_client(args.artifact_dir)
        try:
            inspect_collection(client, contract, matrix)
            rankings["dense"] = {
                case["id"]: dense_rank(client, contract, query, matrix)
                for case, query in zip(cases, queries, strict=True)
            }
        finally:
            client.close()
        rankings["hybrid_rrf"] = {
            case["id"]: reciprocal_rank_fusion(
                rankings["bm25"][case["id"]], rankings["dense"][case["id"]]
            )
            for case in cases
        }
    chunks = {chunk["chunk_id"]: chunk for chunk in corpus["chunks"]}
    by_id = {case["id"]: case for case in cases}
    methods = {}
    for method, scored in rankings.items():
        results = evaluate_rankings(benchmark, scored, cutoff=10)
        for row in results["rows"]:
            case = by_id[row["id"]]
            row["question"] = case["question"]
            row["reference_chunk_ids"] = case["reference_chunk_ids"]
            for item in row["ranked"]:
                chunk = chunks[item["chunk_id"]]
                item.update(
                    {key: chunk[key] for key in ("source", "line_start", "line_end")}
                )
        methods[method] = results
        scores = results["mean"]["5"]
        print(
            f"{method:12} Hit@5={scores['hit']:.4f} "
            f"Recall@5={scores['recall']:.4f} MRR@5={scores['mrr']:.4f} "
            f"NDCG@5={scores['ndcg']:.4f}"
        )
    output = args.artifact_dir / (
        "retrieval_lexical.json" if args.lexical_only else "retrieval_evaluation.json"
    )
    write_json(
        output,
        {
            "status": "completed",
            "corpus_sha256": corpus["corpus_sha256"],
            "benchmark_sha256": benchmark["benchmark_sha256"],
            "index_sha256": None if args.lexical_only else contract["index_sha256"],
            "query_token_audit": audit,
            "chunk_count": len(chunks),
            "answerable_questions": sum(case["answerable"] for case in cases),
            "unanswerable_controls": sum(not case["answerable"] for case in cases),
            "methods": methods,
            "elapsed_seconds": perf_counter() - start,
        },
    )
    print("Report:", output)
    print("DOCUMENT RETRIEVAL EVALUATION COMPLETED")


if __name__ == "__main__":
    main()
