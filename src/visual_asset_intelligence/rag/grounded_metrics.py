"""Evaluate source anchoring and abstention separately from structural safety."""

from dataclasses import asdict


def score_case(case, context, result):
    ids = {chunk_id for chunk_id, _ in context["ranking"]}
    references = set(case["reference_chunk_ids"])
    answerable = case["answerable"]
    passages = context["passages"]
    citations = result["citations"]
    answered = result["status"] == "answered"
    integrity = (
        len(citations) == 1
        and result["answer"] == citations[0]["text"]
        and any(citations[0] == asdict(passage) for passage in passages)
        if answered
        else not citations and result["status"] == "abstained"
    )
    if not integrity:
        raise ValueError("Answer and evidence integrity mismatch.")
    operational_failure = any(
        row["status"] == "provider_error" for row in result["trace"]
    )
    return {
        "answerable": answerable,
        "reference_retrieved": bool(ids & references) if answerable else None,
        "anchor_in_context": (
            any(
                p.source == case["source"]
                and p.chunk_id in references
                and case["anchor"] in p.text
                for p in passages
            )
            if answerable
            else None
        ),
        "answered": answered,
        "citation_integrity": integrity,
        "anchor_supported_answer": (
            answered
            and citations[0]["chunk_id"] in references
            and citations[0]["source"] == case["source"]
            and case["anchor"] in citations[0]["text"]
            if answerable
            else None
        ),
        "correct_control_abstention": (
            not answered
            and result.get("reason") == "no_supported_evidence"
            and not operational_failure
            if not answerable
            else None
        ),
        "operational_failure": operational_failure,
    }


def summarize(rows):
    positives = [r for r in rows if r["metrics"]["answerable"]]
    controls = [r for r in rows if not r["metrics"]["answerable"]]
    flags = [call["status"] for row in rows for call in row["result"]["trace"]]
    return {
        "cases": len(rows),
        "answerable": len(positives),
        "controls": len(controls),
        "references_retrieved": sum(
            r["metrics"]["reference_retrieved"] for r in positives
        ),
        "anchors_in_context": sum(r["metrics"]["anchor_in_context"] for r in positives),
        "answerable_answered": sum(r["metrics"]["answered"] for r in positives),
        "anchor_supported_answers": sum(
            r["metrics"]["anchor_supported_answer"] for r in positives
        ),
        "controls_answered": sum(r["metrics"]["answered"] for r in controls),
        "controls_abstained": sum(not r["metrics"]["answered"] for r in controls),
        "controls_correct_abstention": sum(
            r["metrics"]["correct_control_abstention"] for r in controls
        ),
        "citation_integrity_passed": sum(
            r["metrics"]["citation_integrity"] for r in rows
        ),
        "operational_failures": sum(r["metrics"]["operational_failure"] for r in rows),
        "selection_calls": len(flags),
        "invalid_id_calls": flags.count("invalid_id"),
        "invalid_output_calls": flags.count("invalid_output"),
        "provider_error_calls": flags.count("provider_error"),
    }
