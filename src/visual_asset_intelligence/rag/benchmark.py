"""Resolve authored evidence anchors into corpus-version-specific chunk IDs."""

from visual_asset_intelligence.rag.corpus import canonical_json, digest


def resolve_benchmark(corpus: dict, specification: dict) -> dict:
    if not isinstance(specification, dict) or set(specification) != {"questions"}:
        raise ValueError("Expected only the questions field.")
    questions = specification["questions"]
    if not isinstance(questions, list) or not 1 <= len(questions) <= 100:
        raise ValueError("Invalid benchmark question count.")
    seen_ids = set()
    seen_questions = set()
    resolved = []
    sources = {document["source"] for document in corpus["documents"]}
    for case in questions:
        if not isinstance(case, dict) or set(case) != {
            "id",
            "question",
            "source",
            "anchor",
        }:
            raise ValueError("Invalid question fields.")
        identifier, question, source, anchor = (
            case["id"],
            case["question"],
            case["source"],
            case["anchor"],
        )
        if (
            not isinstance(identifier, str)
            or not identifier
            or len(identifier) > 80
            or identifier in seen_ids
            or not isinstance(question, str)
            or not question.strip()
            or len(question) > 512
            or question.casefold() in seen_questions
        ):
            raise ValueError("Invalid or duplicate question.")
        seen_ids.add(identifier)
        seen_questions.add(question.casefold())
        if source is None and anchor is None:
            matches = []
        else:
            if (
                not isinstance(source, str)
                or source not in sources
                or not isinstance(anchor, str)
                or not anchor.strip()
                or len(anchor) > 150
            ):
                raise ValueError(f"Invalid evidence anchor for {identifier}.")
            matches = [
                chunk["chunk_id"]
                for chunk in corpus["chunks"]
                if chunk["source"] == source and anchor in chunk["text"]
            ]
            if not matches:
                raise ValueError(f"No complete evidence anchor for {identifier}.")
        resolved.append(
            {
                **case,
                "answerable": source is not None,
                "reference_chunk_ids": matches,
            }
        )
    payload = {
        "schema_version": "rag-benchmark-v1",
        "corpus_sha256": corpus["corpus_sha256"],
        "questions": resolved,
    }
    return {**payload, "benchmark_sha256": digest(canonical_json(payload))}


def resolve_heldout_benchmark(corpus: dict, development: dict, specification: dict):
    """Resolve fresh authored cases without reusing development questions/anchors."""
    if development["corpus_sha256"] != corpus["corpus_sha256"]:
        raise ValueError("Held-out and development corpora differ.")
    heldout = resolve_benchmark(corpus, specification)

    def normalize(value):
        return " ".join(value.casefold().split())

    previous = development["questions"]
    ids = {case["id"] for case in previous}
    questions = {normalize(case["question"]) for case in previous}
    anchors = [
        (case["source"], normalize(case["anchor"]))
        for case in previous
        if case["answerable"]
    ]
    for case in heldout["questions"]:
        if case["id"] in ids or normalize(case["question"]) in questions:
            raise ValueError("Held-out benchmark repeats a development case.")
        if case["answerable"]:
            anchor = normalize(case["anchor"])
            if any(
                case["source"] == source and (anchor in old or old in anchor)
                for source, old in anchors
            ):
                raise ValueError("Held-out benchmark repeats a development anchor.")
    if {case["answerable"] for case in heldout["questions"]} != {False, True}:
        raise ValueError("Held-out benchmark requires answerable cases and controls.")
    return heldout
