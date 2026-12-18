"""Validate the fresh release questions without inference or a live index."""

from copy import deepcopy
from pathlib import Path

import pytest

from scripts.evaluate_heldout_documents import load_benchmarks
from visual_asset_intelligence.rag.benchmark import (
    resolve_benchmark,
    resolve_heldout_benchmark,
)
from visual_asset_intelligence.rag.corpus import (
    build_corpus,
    load_source_names,
    read_json,
    write_json,
)

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def inputs():
    corpus = build_corpus(ROOT, load_source_names(ROOT / "docs/rag_sources.json"))
    development = resolve_benchmark(corpus, read_json(ROOT / "docs/rag_questions.json"))
    return corpus, development, read_json(ROOT / "docs/rag_release_questions.json")


def test_release_cases_resolve_to_distinct_evidence(inputs):
    corpus, development, specification = inputs
    heldout = resolve_heldout_benchmark(corpus, development, specification)
    assert heldout["benchmark_sha256"] != development["benchmark_sha256"]
    assert sum(case["answerable"] for case in heldout["questions"]) == 12
    assert sum(not case["answerable"] for case in heldout["questions"]) == 6


@pytest.mark.parametrize("field", ["id", "question", "anchor"])
def test_development_case_reuse_rejected(inputs, field):
    corpus, development, specification = inputs
    modified = deepcopy(specification)
    old = development["questions"][0]
    modified["questions"][0][field] = old[field]
    if field == "anchor":
        modified["questions"][0]["source"] = old["source"]
    with pytest.raises(ValueError, match="repeats a development"):
        resolve_heldout_benchmark(corpus, development, modified)


def test_control_group_required(inputs):
    corpus, development, specification = inputs
    modified = {
        "questions": [c for c in specification["questions"] if c["source"] is not None]
    }
    with pytest.raises(ValueError, match="answerable cases and controls"):
        resolve_heldout_benchmark(corpus, development, modified)


def test_reads_existing_artifacts_without_rewriting(tmp_path, inputs):
    corpus, development, _ = inputs
    corpus_path = tmp_path / "corpus.json"
    benchmark_path = tmp_path / "benchmark.json"
    write_json(corpus_path, corpus)
    write_json(benchmark_path, development)
    before = (corpus_path.read_bytes(), benchmark_path.read_bytes())
    _, _, release = load_benchmarks(tmp_path, ROOT)
    assert len(release["questions"]) == 18
    assert before == (corpus_path.read_bytes(), benchmark_path.read_bytes())
    write_json(benchmark_path, {**development, "benchmark_sha256": "0" * 64})
    with pytest.raises(ValueError, match="stale or modified"):
        load_benchmarks(tmp_path, ROOT)
