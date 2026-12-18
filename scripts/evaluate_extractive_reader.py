"""Evaluate the local span reader on exactly the existing RAG evidence."""

import argparse
import json
from pathlib import Path
from time import perf_counter

from visual_asset_intelligence.rag.corpus import read_json, write_json
from visual_asset_intelligence.rag.extractive_reader import (
    DEFAULT_MARGIN,
    SENSITIVITY_MARGINS,
    LocalExtractiveReader,
    render_reader_answer,
)
from visual_asset_intelligence.rag.grounded_runtime import prepare_contexts
from visual_asset_intelligence.rag.grounding import TOP_K
from visual_asset_intelligence.rag.index import load_verified_inputs
from visual_asset_intelligence.rag.reader_metrics import (
    score_reader_case,
    summarize_reader,
    verify_paired_baseline,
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
    parser.add_argument("--batch-size", type=int, choices=range(1, 17), default=4)
    parser.add_argument("--allow-download", action="store_true")
    parser.add_argument("--question", help="Ask an individual question instead.")
    parser.add_argument("--baseline", type=Path, help="Prior Qwen benchmark JSON.")
    args = parser.parse_args()
    individual = args.question is not None
    if individual and args.baseline is not None:
        parser.error("--baseline requires a benchmark run.")
    start = perf_counter()
    corpus, benchmark = load_verified_inputs(
        args.artifact_dir, args.sources, args.questions, args.root
    )
    questions = (
        [args.question]
        if individual
        else [case["question"] for case in benchmark["questions"]]
    )
    print(f"Retrieving evidence for {len(questions)} questions...", flush=True)
    contexts, audit, index_sha = prepare_contexts(
        corpus,
        args.artifact_dir,
        questions,
        threads=args.threads,
        batch_size=8,
    )
    print("MiniLM and Qdrant closed. Starting the extractive reader.", flush=True)
    reader = LocalExtractiveReader(
        allow_download=args.allow_download, threads=args.threads
    )
    output = args.artifact_dir / (
        "reader_answer.json" if individual else "reader_evaluation.json"
    )
    rows = []
    sensitivity = {threshold: [] for threshold in SENSITIVITY_MARGINS}
    report = {
        "status": "incomplete",
        "scope": "single_question" if individual else "authored_development_benchmark",
        "top_k": TOP_K,
        "retrieval": "hybrid_rrf",
        "corpus_sha256": corpus["corpus_sha256"],
        "benchmark_sha256": None if individual else benchmark["benchmark_sha256"],
        "index_sha256": index_sha,
        "query_token_audit": audit,
        "reader": reader.provenance,
        "default_margin": DEFAULT_MARGIN,
        "records": rows,
    }
    try:
        for i, (question, context) in enumerate(zip(questions, contexts, strict=True)):
            before = perf_counter()
            candidates, reader_audit = reader.candidates(
                question, context["passages"], batch_size=args.batch_size
            )
            result = render_reader_answer(corpus, context["passages"], candidates)
            row = {
                "question": question,
                "retrieved_chunk_ids": [chunk_id for chunk_id, _ in context["ranking"]],
                "passage_count": len(context["passages"]),
                "reader_audit": reader_audit,
                "result": result,
                "elapsed_seconds": perf_counter() - before,
            }
            if not individual:
                case = benchmark["questions"][i]
                row["id"] = case["id"]
                row["metrics"] = score_reader_case(case, context, result)
                for threshold in SENSITIVITY_MARGINS:
                    variant = render_reader_answer(
                        corpus, context["passages"], candidates, threshold=threshold
                    )
                    sensitivity[threshold].append(
                        {
                            "metrics": score_reader_case(case, context, variant),
                            "result": variant,
                        }
                    )
            rows.append(row)
            margin = result["reader"]["best_margin"]
            print(f"[{i + 1}/{len(questions)}] {question}", flush=True)
            print(f"  {result['status']}; margin={margin}", flush=True)
            print(f"  Short answer: {result['short_answer']}", flush=True)
            for citation in result["citations"]:
                print(
                    f"  Source: {citation['source']}:"
                    f"{citation['line_start']}-{citation['line_end']}",
                    flush=True,
                )
        if args.baseline is not None:
            report["paired_qwen_summary"] = verify_paired_baseline(
                report, read_json(args.baseline), contexts
            )
        report["status"] = "completed"
    finally:
        try:
            reader.close()
        finally:
            report["elapsed_seconds"] = perf_counter() - start
            if not individual:
                report["summary"] = summarize_reader(rows)
                report["threshold_sensitivity"] = {
                    str(threshold): summarize_reader(variants)
                    for threshold, variants in sensitivity.items()
                }
            write_json(output, report)
    if not individual:
        print(json.dumps(report["summary"], indent=2))
    print("Report:", output)
    print("EXTRACTIVE READER EXECUTION COMPLETED (quality reported separately)")


if __name__ == "__main__":
    main()
