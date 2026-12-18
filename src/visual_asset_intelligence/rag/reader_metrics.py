"""Paired evidence metrics and independent extracted-span integrity."""

from visual_asset_intelligence.rag.grounded_metrics import score_case, summarize


def score_reader_case(case, context, result):
    metrics = score_case(case, context, result)
    span = result["answer_span"]
    answered = result["status"] == "answered"
    inside_anchor = None
    if answered:
        citation = result["citations"][0]
        start = span["char_start"] - citation["char_start"]
        end = span["char_end"] - citation["char_start"]
        text = citation["text"]
        if (
            not 0 <= start < end <= len(text)
            or text[start:end] != span["text"]
            or result["short_answer"] != span["text"]
            or any(
                span[key] != citation[key]
                for key in ("source", "source_sha256", "chunk_id")
            )
            or span["line_start"] != citation["line_start"] + text.count("\n", 0, start)
            or span["line_end"] != citation["line_start"] + text.count("\n", 0, end - 1)
        ):
            raise ValueError("Answer-span integrity mismatch.")
        if case["answerable"]:
            # This is a conservative positional check, not short-answer accuracy.
            inside_anchor = False
            if metrics["anchor_supported_answer"]:
                anchor = case["anchor"]
                offset = text.find(anchor)
                while offset != -1:
                    if offset <= start < end <= offset + len(anchor):
                        inside_anchor = True
                        break
                    offset = text.find(anchor, offset + 1)
    else:
        if span is not None or result["short_answer"] is not None:
            raise ValueError("Abstention must not publish an extracted answer.")
        if case["answerable"]:
            inside_anchor = False
    return {
        **metrics,
        "span_integrity": True,
        "span_inside_anchor": inside_anchor,
    }


def summarize_reader(rows):
    summary = summarize(rows)
    # Qwen JSON selection diagnostics are not applicable to this reader.
    for field in (
        "selection_calls",
        "invalid_id_calls",
        "invalid_output_calls",
        "provider_error_calls",
    ):
        summary.pop(field)
    summary.update(
        {
            "span_integrity_passed": sum(r["metrics"]["span_integrity"] for r in rows),
            "spans_inside_anchor": sum(
                bool(r["metrics"]["span_inside_anchor"]) for r in rows
            ),
        }
    )
    return summary


def verify_paired_baseline(report, baseline, contexts):
    """Compare only runs with the same corpus, benchmark, index and retrieval."""
    for key in ("corpus_sha256", "benchmark_sha256", "index_sha256", "top_k"):
        if report[key] != baseline.get(key):
            raise ValueError(f"Qwen baseline differs in {key}.")
    if baseline.get("status") != "completed":
        raise ValueError("Qwen baseline is not complete.")
    old_rows = baseline["records"]
    if len(old_rows) != len(contexts) or len(old_rows) != len(report["records"]):
        raise ValueError("Paired case count differs.")
    for old, new, context in zip(old_rows, report["records"], contexts, strict=True):
        if (
            old["id"] != new["id"]
            or old["question"] != new["question"]
            or old["retrieved_chunk_ids"] != [i for i, _ in context["ranking"]]
            or old["passage_count"] != len(context["passages"])
        ):
            raise ValueError("Qwen baseline and reader retrieval are not paired.")
    return baseline["summary"]
