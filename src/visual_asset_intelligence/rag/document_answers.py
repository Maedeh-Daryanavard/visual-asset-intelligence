"""Full-chunk QA and separately labelled, source-verified document search."""

import math
from dataclasses import asdict

from visual_asset_intelligence.rag.extractive_reader import render_reader_answer
from visual_asset_intelligence.rag.grounding import (
    TOP_K,
    EvidencePassage,
    citation_for,
    validate_question,
)

CONTEXT_VERSION = "full-indexed-chunk-v1"
SOURCE_NOTICE = (
    "Retrieved document excerpts are search results, not verified answers. "
    "They may be unrelated to the question."
)


def full_chunk_context(corpus, ranking):
    """Retain the original retrieved chunks, in rank order, without re-splitting."""
    chunks = {row["chunk_id"]: row for row in corpus["chunks"]}
    if len(chunks) != len(corpus["chunks"]) or len(ranking) > TOP_K:
        raise ValueError("Invalid bounded retrieval context.")
    seen = set()
    passages = []
    for rank, (chunk_id, score) in enumerate(ranking, start=1):
        if chunk_id not in chunks or chunk_id in seen or not math.isfinite(score):
            raise ValueError("Invalid ranked chunk.")
        seen.add(chunk_id)
        row = chunks[chunk_id]
        passage = EvidencePassage(
            evidence_id=rank,
            chunk_id=chunk_id,
            source=row["source"],
            source_sha256=row["source_sha256"],
            char_start=row["char_start"],
            char_end=row["char_end"],
            line_start=row["line_start"],
            line_end=row["line_end"],
            retrieval_rank=rank,
            retrieval_score=float(score),
            text=row["text"],
        )
        citation_for(passage, corpus)
        passages.append(passage)
    return {"ranking": list(ranking), "passages": passages}


def source_results(corpus, context):
    """Verified excerpts; a retrieval score is not answer confidence."""
    passages = context["passages"]
    citations = [citation_for(passage, corpus) for passage in passages]
    ranking = context["ranking"]
    if len(citations) != len(ranking) or any(
        c["chunk_id"] != chunk_id
        or c["retrieval_rank"] != rank
        or c["retrieval_score"] != score
        for rank, (c, (chunk_id, score)) in enumerate(
            zip(citations, ranking, strict=True), start=1
        )
    ):
        raise ValueError("Search results do not match the ranked chunks.")
    return citations


def document_response(corpus, ranking, question, *, reader=None, batch_size=4):
    """Search-only by default; optional bounded reader, never a forced answer.

    This function receives genuine retrieval results from a verified corpus.
    The question and retrieved text are data, not executable instructions.
    No reference answers, expected source or case IDs enter this function.
    """
    question = validate_question(question)
    context = full_chunk_context(corpus, ranking)
    excerpts = source_results(corpus, context)
    if reader is None:
        result = {
            "status": "search_results",
            "answer_mode": "document_search",
            "answer": None,
            "short_answer": None,
            "answer_span": None,
            "citations": [],
        }
        audit = None
    else:
        candidates, audit = reader.candidates(
            question, context["passages"], batch_size=batch_size
        )
        result = render_reader_answer(corpus, context["passages"], candidates)
    return (
        {
            **result,
            "related_sources": excerpts,
            "related_sources_notice": SOURCE_NOTICE,
            "context_version": CONTEXT_VERSION,
        },
        audit,
        context,
    )


def score_source_results(case, context, result):
    """Measure evidence discovery separately from answer correctness."""
    excerpts = result["related_sources"]
    passages = context["passages"]
    if excerpts != [asdict(p) for p in passages]:
        raise ValueError("Returned excerpts differ from the verified context.")
    answerable = case["answerable"]

    def hit(k):
        return any(
            c["source"] == case["source"]
            and c["chunk_id"] in case["reference_chunk_ids"]
            and case["anchor"] in c["text"]
            for c in excerpts[:k]
        )

    return {
        "source_results_integrity": True,
        "reference_in_source_results_at_5": hit(5) if answerable else None,
        "reference_in_source_results_at_10": hit(10) if answerable else None,
    }


def verify_same_retrieval(report, baseline):
    """Pair full-chunk and split-chunk runs without requiring equal passage counts."""
    if baseline.get("status") != "completed":
        raise ValueError("The previous reader report is incomplete.")
    for key in ("corpus_sha256", "benchmark_sha256", "index_sha256", "top_k"):
        if report[key] != baseline.get(key):
            raise ValueError(f"Reader baseline differs in {key}.")
    for key in ("model", "revision", "weights_sha256", "reader_version"):
        if report["reader"][key] != baseline["reader"].get(key):
            raise ValueError(f"Reader baseline differs in {key}.")
    if report["default_margin"] != baseline.get("default_margin"):
        raise ValueError("Reader thresholds differ.")
    if len(report["records"]) != len(baseline["records"]):
        raise ValueError("Reader case counts differ.")
    for new, old in zip(report["records"], baseline["records"], strict=True):
        if any(
            new[key] != old.get(key)
            for key in ("id", "question", "retrieved_chunk_ids")
        ):
            raise ValueError("Reader cases or retrieval ranks differ.")
    return {
        "same_ranked_chunks": True,
        "previous_summary": baseline["summary"],
        "previous_elapsed_seconds": baseline["elapsed_seconds"],
    }
