"""Run real local extractive RAG; evaluate references only after generation."""

import argparse
import json
from pathlib import Path
from time import perf_counter

from visual_asset_intelligence.rag.corpus import write_json
from visual_asset_intelligence.rag.grounded_metrics import score_case, summarize
from visual_asset_intelligence.rag.grounded_runtime import (
    LocalEvidenceSelector,
    prepare_contexts,
)
from visual_asset_intelligence.rag.grounding import (
    PROMPT_VERSION,
    TOP_K,
    select_grounded,
)
from visual_asset_intelligence.rag.index import load_verified_inputs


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
    parser.add_argument("--timeout", type=float, default=120)
    parser.add_argument("--question", help="Ask an individual question instead.")
    args = parser.parse_args()
    if not 0 < args.timeout <= 600:
        parser.error("Timeout must be within (0, 600] seconds.")
    started = perf_counter()
    corpus, benchmark = load_verified_inputs(
        args.artifact_dir, args.sources, args.questions, args.root
    )
    individual = args.question is not None
    questions = (
        [args.question]
        if individual
        else [c["question"] for c in benchmark["questions"]]
    )
    print(f"Retrieving evidence for {len(questions)} questions...", flush=True)
    contexts, audit, index_sha = prepare_contexts(
        corpus,
        args.artifact_dir,
        questions,
        threads=args.threads,
        batch_size=args.batch_size,
    )
    print("MiniLM and Qdrant closed. Starting local Qwen selection.", flush=True)
    selector = LocalEvidenceSelector(threads=args.threads, timeout=args.timeout)
    rows = []
    report = {
        "status": "incomplete",
        "scope": "single_question" if individual else "authored_benchmark",
        "prompt_version": PROMPT_VERSION,
        "retrieval": "hybrid_rrf",
        "top_k": TOP_K,
        "corpus_sha256": corpus["corpus_sha256"],
        "benchmark_sha256": benchmark["benchmark_sha256"] if not individual else None,
        "index_sha256": index_sha,
        "query_token_audit": audit,
        "generation": selector.provenance,
        "records": rows,
    }
    output = args.artifact_dir / (
        "rag_answer.json" if individual else "grounded_rag_evaluation.json"
    )
    failed = False
    try:
        for i, (question, context) in enumerate(zip(questions, contexts, strict=True)):
            before = perf_counter()
            result = select_grounded(question, context["passages"], corpus, selector)
            row = {
                "question": question,
                "retrieved_chunk_ids": [chunk_id for chunk_id, _ in context["ranking"]],
                "passage_count": len(context["passages"]),
                "result": result,
                "elapsed_seconds": perf_counter() - before,
            }
            if not individual:
                case = benchmark["questions"][i]
                row["id"] = case["id"]
                row["metrics"] = score_case(case, context, result)
            rows.append(row)
            print(f"[{i + 1}/{len(questions)}] {question}", flush=True)
            print(f"  {result['status']}: {result['answer']}", flush=True)
            for citation in result["citations"]:
                print(
                    f"  Source: {citation['source']}:"
                    f"{citation['line_start']}-{citation['line_end']}",
                    flush=True,
                )
            if result.get("reason") == "generation_unavailable":
                failed = True
                break
        if not failed:
            report["status"] = "completed"
    finally:
        try:
            selector.close()
        finally:
            report["elapsed_seconds"] = perf_counter() - started
            if not individual:
                report["summary"] = summarize(rows)
            write_json(output, report)
    if not individual:
        print(json.dumps(report["summary"], indent=2))
    print("Report:", output)
    if failed:
        raise RuntimeError("Local generation unavailable; inspect the partial report.")
    print("GROUNDED RAG EXECUTION COMPLETED (quality reported separately)")


if __name__ == "__main__":
    main()
