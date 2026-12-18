"""Validate the real local document API against prebuilt verified documents."""

import argparse
import hashlib
from pathlib import Path
from urllib.parse import urlsplit

import httpx

from visual_asset_intelligence.rag.corpus import (
    load_source_names,
    read_json,
    verify_corpus,
    write_json,
)
from visual_asset_intelligence.rag.index import cache_paths, identity
from visual_asset_intelligence.schemas.document_rag import RagConfig, RagResponse


def fingerprint(paths):
    hashes = {}
    for path in paths:
        with path.open("rb") as stream:
            hashes[path.name] = hashlib.file_digest(stream, "sha256").hexdigest()
    return hashes


def check_source(excerpt, corpus):
    chunks = {c["chunk_id"]: c for c in corpus["chunks"]}
    chunk = chunks[excerpt.chunk_id]
    start = excerpt.char_start - chunk["char_start"]
    end = excerpt.char_end - chunk["char_start"]
    text = chunk["text"]
    assert 0 <= start < end <= len(text)
    assert excerpt.text == text[start:end]
    assert excerpt.source == chunk["source"]
    assert excerpt.source_sha256 == chunk["source_sha256"]
    assert excerpt.line_start == chunk["line_start"] + text.count("\n", 0, start)
    assert excerpt.line_end == chunk["line_start"] + text.count("\n", 0, end - 1)


def run(args):
    url = urlsplit(args.base_url)
    if (
        url.scheme != "http"
        or url.hostname not in {"127.0.0.1", "localhost"}
        or url.username
        or url.password
        or url.path not in {"", "/"}
        or url.query
        or url.fragment
    ):
        raise ValueError("Use a local loopback API base URL.")
    raw = read_json(args.artifact_dir / "corpus.json")
    config = raw["chunking"]
    corpus = verify_corpus(
        raw,
        Path("."),
        load_source_names(Path("docs/rag_sources.json")),
        max_chars=config["max_chars"],
        overlap_chars=config["overlap_chars"],
    )
    contract = identity(corpus)
    paths = [
        args.artifact_dir / "corpus.json",
        *cache_paths(args.artifact_dir, contract),
    ]
    before = fingerprint(paths)
    rows = []

    with httpx.Client(
        base_url=args.base_url, timeout=120, follow_redirects=False, trust_env=False
    ) as client:
        response = client.get("/rag/config")
        response.raise_for_status()
        cfg = RagConfig.model_validate(response.json())
        assert cfg.enabled and cfg.default_mode == "search"
        assert cfg.experimental_qa_enabled == args.experimental_qa
        assert response.headers["Cache-Control"] == "no-store"
        assert cfg.top_k == 10 and cfg.offline_only
        print("PASS: RAG configuration and explicit mode gate", flush=True)

        def query(question, mode=None):
            data = {"question": question}
            if mode is not None:
                data["mode"] = mode
            response = client.post("/rag/query", json=data)
            response.raise_for_status()
            assert response.headers["Cache-Control"] == "no-store"
            body = RagResponse.model_validate(response.json())
            assert body.question == question
            assert body.mode == (mode or "search")
            assert body.corpus_sha256 == corpus["corpus_sha256"]
            assert body.index_sha256 == contract["index_sha256"]
            assert len(body.related_sources) == min(10, len(corpus["chunks"]))
            for excerpt in [*body.related_sources, *body.citations]:
                check_source(excerpt, corpus)
            rows.append(body.model_dump(mode="json"))
            return body

        for payload in (
            {"question": " "},
            {"question": "q" * 513},
            {"question": 123},
            {"question": "q", "artifact_dir": "../other"},
            {"question": "q", "mode": "generate"},
            {"question": "q", "top_k": 100},
        ):
            assert client.post("/rag/query", json=payload).status_code == 422
        print("PASS: bounded requests and no client-controlled paths", flush=True)

        expiry = "How long is an unconfirmed assistant plan valid?"
        pixel_limit = (
            "What upper bound on decoded image pixel count does the "
            "generation architecture enforce?"
        )
        unknown = (
            "What was the outdoor temperature in Groningen at noon on 7 April 2024?"
        )
        for question, source, anchor in (
            (expiry, "docs/assistant_api.md", "expire after 120 seconds"),
            (pixel_limit, "docs/generation_architecture.md", "25 million pixels"),
        ):
            body = query(question)
            assert body.status == "search_results"
            assert body.answer is None and not body.citations and body.reader is None
            assert any(
                excerpt.source == source and anchor in excerpt.text
                for excerpt in body.related_sources
            )
            print("PASS: reference in verified source results —", question, flush=True)

        body = query(unknown)
        assert body.status == "search_results"
        assert body.answer is None and not body.citations
        print("PASS: search results are not silently promoted to an answer", flush=True)

        quality = None
        if args.experimental_qa:
            answer = query(pixel_limit, "experimental_qa")
            control = query(unknown, "experimental_qa")
            assert answer.status in {"answered", "abstained"}
            assert control.status in {"answered", "abstained"}
            assert answer.reader is not None and control.reader is not None
            quality = {
                "pixel_limit_expected_exact": answer.answer == "25 million pixels",
                "unknown_correct_abstention": control.status == "abstained",
                "note": "Two development probes, not an independent accuracy test.",
            }
            print("PASS: reader outcomes and exact source contract", flush=True)
            print("Quality probes:", quality, flush=True)
        else:
            assert (
                client.post(
                    "/rag/query",
                    json={"question": pixel_limit, "mode": "experimental_qa"},
                ).status_code
                == 503
            )
            print("PASS: experimental mode disabled", flush=True)

    assert fingerprint(paths) == before
    print("PASS: corpus and embedding cache unchanged", flush=True)
    write_json(
        args.output,
        {
            "status": "passed",
            "scope": "development_api_smoke",
            "config": cfg.model_dump(mode="json"),
            "corpus_sha256": corpus["corpus_sha256"],
            "index_sha256": contract["index_sha256"],
            "artifact_hashes_before_after_equal": True,
            "quality_probes": quality,
            "records": rows,
        },
    )
    print("Report:", args.output)
    print("DOCUMENT RAG API VALIDATION PASSED")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-dir", type=Path, required=True)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--experimental-qa", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
