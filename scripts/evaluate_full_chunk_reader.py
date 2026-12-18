"""Evaluate full original chunks with the existing offline reader and index."""

import argparse
import json
from pathlib import Path
from time import perf_counter

from visual_asset_intelligence.rag.corpus import read_json, write_json
from visual_asset_intelligence.rag.document_answers import (
    CONTEXT_VERSION,
    document_response,
    score_source_results,
    verify_same_retrieval,
)
from visual_asset_intelligence.rag.extractive_reader import (
    DEFAULT_MARGIN,
    LocalExtractiveReader,
)
from visual_asset_intelligence.rag.grounded_runtime import prepare_contexts
from visual_asset_intelligence.rag.grounding import TOP_K
from visual_asset_intelligence.rag.index import load_verified_inputs
from visual_asset_intelligence.rag.reader_metrics import (
    score_reader_case,
    summarize_reader,
)


def summarize(rows):
    result = summarize_reader(rows)
    for field in (
        "source_results_integrity",
        "reference_in_source_results_at_5",
        "reference_in_source_results_at_10",
    ):
        result[field] = sum(bool(row["metrics"][field]) for row in rows)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--artifact-dir", type=Path, required=True)
    parser.add_argument("--sources", type=Path, default=Path("docs/rag_sources.json"))
    parser.add_argument(
        "--questions", type=Path, default=Path("docs/rag_questions.json")
    )
    parser.add_argument("--threads", type=int, choices=range(1, 9), default=4)
    parser.add_argument("--batch-size", type=int, choices=range(1, 17), default=4)
    parser.add_argument("--baseline", type=Path, required=True)
    args = parser.parse_args()
    started = perf_counter()
    corpus, benchmark = load_verified_inputs(
        args.artifact_dir, args.sources, args.questions, args.root
    )
    cases = benchmark["questions"]
    questions = [case["question"] for case in cases]
    baseline = read_json(args.baseline)
    contexts, audit, index_sha = prepare_contexts(
        corpus, args.artifact_dir, questions, threads=args.threads, batch_size=8
    )
    rows = []
    output = args.artifact_dir / "full_chunk_reader_evaluation.json"
    print("Retrieval completed. Loading cached reader.", flush=True)
    reader = LocalExtractiveReader(allow_download=False, threads=args.threads)
    report = {
        "status": "incomplete",
        "scope": "authored_development_benchmark",
        "context_version": CONTEXT_VERSION,
        "retrieval": "hybrid_rrf",
        "top_k": TOP_K,
        "corpus_sha256": corpus["corpus_sha256"],
        "benchmark_sha256": benchmark["benchmark_sha256"],
        "index_sha256": index_sha,
        "query_token_audit": audit,
        "reader": reader.provenance,
        "default_margin": DEFAULT_MARGIN,
        "records": rows,
    }
    try:
        # Validate all pairing metadata and ranking identities before model scoring.
        # The report's reference labels do not influence the reader.
        preview = {
            **report,
            "records": [
                {
                    "id": case["id"],
                    "question": case["question"],
                    "retrieved_chunk_ids": [i for i, _ in retrieved["ranking"]],
                }
                for case, retrieved in zip(cases, contexts, strict=True)
            ],
        }
        report["paired_split_reader"] = verify_same_retrieval(preview, baseline)
        for i, (case, retrieved) in enumerate(zip(cases, contexts, strict=True), 1):
            t0 = perf_counter()
            result, reader_audit, context = document_response(
                corpus,
                retrieved["ranking"],
                case["question"],
                reader=reader,
                batch_size=args.batch_size,
            )
            metrics = {
                **score_reader_case(case, context, result),
                **score_source_results(case, context, result),
            }
            row = {
                "id": case["id"],
                "question": case["question"],
                "retrieved_chunk_ids": [key for key, _ in context["ranking"]],
                "passage_count": len(context["passages"]),
                "reader_audit": reader_audit,
                "result": result,
                "metrics": metrics,
                "elapsed_seconds": perf_counter() - t0,
            }
            rows.append(row)
            print(f"[{i}/{len(cases)}] {case['question']}", flush=True)
            print(
                f"  {result['status']}; "
                f"margin={result['reader']['best_margin']}; "
                f"short answer={result['short_answer']}",
                flush=True,
            )
            print(
                f"  Reference in search results @5/@10: "
                f"{metrics['reference_in_source_results_at_5']}/"
                f"{metrics['reference_in_source_results_at_10']}",
                flush=True,
            )
        report["status"] = "completed"
    finally:
        try:
            reader.close()
        finally:
            report["elapsed_seconds"] = perf_counter() - started
            report["summary"] = summarize(rows)
            write_json(output, report)
    print(json.dumps(report["summary"], indent=2))
    print("Report:", output)
    print("FULL CHUNK READER EVALUATION COMPLETED")


if __name__ == "__main__":
    main()
