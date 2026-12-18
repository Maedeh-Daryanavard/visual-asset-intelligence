"""Evaluate fresh document questions without modifying the development benchmark."""

import argparse
import json
from pathlib import Path
from time import perf_counter

from visual_asset_intelligence.rag.benchmark import resolve_heldout_benchmark
from visual_asset_intelligence.rag.corpus import (
    canonical_json,
    load_source_names,
    read_json,
    verify_corpus,
    write_json,
)


def load_benchmarks(artifact_dir, root):
    from visual_asset_intelligence.rag.benchmark import resolve_benchmark

    raw = read_json(artifact_dir / "corpus.json")
    corpus = verify_corpus(
        raw,
        root,
        load_source_names(root / "docs/rag_sources.json"),
        max_chars=raw["chunking"]["max_chars"],
        overlap_chars=raw["chunking"]["overlap_chars"],
    )
    development = resolve_benchmark(corpus, read_json(root / "docs/rag_questions.json"))
    if canonical_json(development) != canonical_json(
        read_json(artifact_dir / "benchmark.json")
    ):
        raise ValueError("Development benchmark is stale or modified.")
    heldout = resolve_heldout_benchmark(
        corpus, development, read_json(root / "docs/rag_release_questions.json")
    )
    return corpus, development, heldout


def evaluate_case(corpus, case, ranking, reader, *, batch_size=4):
    from visual_asset_intelligence.rag.document_answers import (
        document_response,
        score_source_results,
    )
    from visual_asset_intelligence.rag.reader_metrics import score_reader_case

    question = case["question"]
    # Expected answers and anchors never enter retrieval or the reader.
    search, _, context = document_response(corpus, ranking, question)
    metrics = score_source_results(case, context, search)
    if (
        search["status"] != "search_results"
        or search["answer_mode"] != "document_search"
        or any(
            search[key] is not None for key in ("answer", "short_answer", "answer_span")
        )
        or search["citations"]
    ):
        raise ValueError("Search-only mode unexpectedly produced an answer.")
    result, audit, reader_context = document_response(
        corpus, ranking, question, reader=reader, batch_size=batch_size
    )
    if (
        search["related_sources"] != result["related_sources"]
        or score_source_results(case, reader_context, result) != metrics
    ):
        raise ValueError("Search and reader evidence differ.")
    return {
        "id": case["id"],
        "question": question,
        "reference_source": case["source"],
        "reference_anchor": case["anchor"],
        "retrieved_chunk_ids": [key for key, _ in ranking],
        "reader_audit": audit,
        "result": result,
        "metrics": {
            **metrics,
            **score_reader_case(case, reader_context, result),
            "search_only_contract": True,
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--artifact-dir", type=Path, required=True)
    parser.add_argument("--threads", type=int, choices=range(1, 9), default=4)
    parser.add_argument("--batch-size", type=int, choices=range(1, 17), default=4)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    corpus, development, benchmark = load_benchmarks(args.artifact_dir, args.root)
    cases = benchmark["questions"]
    print("Corpus SHA256:", corpus["corpus_sha256"])
    print("Development benchmark SHA256:", development["benchmark_sha256"])
    print("Held-out benchmark SHA256:", benchmark["benchmark_sha256"])
    print("Answerable:", sum(c["answerable"] for c in cases))
    print("Controls:", sum(not c["answerable"] for c in cases))
    if args.verify_only:
        print("HELD-OUT QUESTION VALIDATION PASSED (NO MODEL LOADING)")
        return

    from scripts.evaluate_full_chunk_reader import summarize
    from visual_asset_intelligence.rag.document_answers import CONTEXT_VERSION
    from visual_asset_intelligence.rag.extractive_reader import (
        DEFAULT_MARGIN,
        LocalExtractiveReader,
    )
    from visual_asset_intelligence.rag.grounded_runtime import prepare_contexts
    from visual_asset_intelligence.rag.grounding import TOP_K

    start = perf_counter()
    contexts, audit, index_sha = prepare_contexts(
        corpus,
        args.artifact_dir,
        [case["question"] for case in cases],
        threads=args.threads,
        batch_size=8,
    )
    print("Retrieval completed. Loading cached experimental reader.", flush=True)
    reader = LocalExtractiveReader(allow_download=False, threads=args.threads)
    rows = []
    output = args.artifact_dir / "heldout_document_evaluation.json"
    report = {
        "status": "incomplete",
        "scope": "fresh_authored_questions_same_corpus",
        "corpus_sha256": corpus["corpus_sha256"],
        "development_benchmark_sha256": development["benchmark_sha256"],
        "benchmark_sha256": benchmark["benchmark_sha256"],
        "index_sha256": index_sha,
        "context_version": CONTEXT_VERSION,
        "retrieval": "hybrid_rrf",
        "top_k": TOP_K,
        "query_token_audit": audit,
        "reader": reader.provenance,
        "default_margin": DEFAULT_MARGIN,
        "records": rows,
    }
    try:
        for i, (case, retrieved) in enumerate(zip(cases, contexts, strict=True), 1):
            t0 = perf_counter()
            row = evaluate_case(
                corpus, case, retrieved["ranking"], reader, batch_size=args.batch_size
            )
            row["elapsed_seconds"] = perf_counter() - t0
            rows.append(row)
            result = row["result"]
            metrics = row["metrics"]
            print(
                f"[{i:02}/{len(cases)}] {case['id']}: {result['status']}; "
                f"hit@10={metrics['reference_in_source_results_at_10']}; "
                f"span-in-anchor={metrics['span_inside_anchor']}",
                flush=True,
            )
        report["status"] = "completed"
    finally:
        try:
            reader.close()
        finally:
            report["elapsed_seconds"] = perf_counter() - start
            report["summary"] = {
                **summarize(rows),
                "search_only_contract_passed": sum(
                    r["metrics"]["search_only_contract"] for r in rows
                ),
            }
            write_json(output, report)
    print(json.dumps(report["summary"], indent=2))
    print("Report:", output)
    print("HELD-OUT DOCUMENT EVALUATION COMPLETED (quality reported separately)")


if __name__ == "__main__":
    main()
