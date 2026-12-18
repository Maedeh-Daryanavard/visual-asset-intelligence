"""Build or verify the local RAG corpus and authored retrieval references."""

import argparse
from pathlib import Path

from visual_asset_intelligence.rag.benchmark import resolve_benchmark
from visual_asset_intelligence.rag.corpus import (
    build_corpus,
    canonical_json,
    load_source_names,
    read_json,
    verify_corpus,
    write_json,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--sources", type=Path, required=True)
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-chars", type=int, default=900)
    parser.add_argument("--overlap-chars", type=int, default=150)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    sources = load_source_names(args.sources)
    specification = read_json(args.questions, limit=128 * 1024)
    config = {"max_chars": args.max_chars, "overlap_chars": args.overlap_chars}
    corpus_path = args.output_dir / "corpus.json"
    benchmark_path = args.output_dir / "benchmark.json"
    if args.verify_only:
        corpus = verify_corpus(read_json(corpus_path), args.root, sources, **config)
        benchmark = resolve_benchmark(corpus, specification)
        if canonical_json(read_json(benchmark_path)) != canonical_json(benchmark):
            raise ValueError("Benchmark differs from the current corpus or questions.")
    else:
        corpus = build_corpus(args.root, sources, **config)
        benchmark = resolve_benchmark(corpus, specification)
        # Only publish after both corpora and references are valid.
        protected = {args.sources.resolve(), args.questions.resolve()}
        protected.update((args.root / name).resolve() for name in sources)
        if corpus_path.resolve() in protected or benchmark_path.resolve() in protected:
            raise ValueError("Refusing to overwrite input files.")
        write_json(corpus_path, corpus)
        write_json(benchmark_path, benchmark)

    print("Documents:", len(corpus["documents"]))
    print("Chunks:", len(corpus["chunks"]))
    answerable = sum(q["answerable"] for q in benchmark["questions"])
    print("Answerable questions:", answerable)
    print("Unanswerable controls:", len(benchmark["questions"]) - answerable)
    print("Corpus SHA256:", corpus["corpus_sha256"])
    print("Benchmark SHA256:", benchmark["benchmark_sha256"])
    print("Output:", args.output_dir)
    print(
        "RAG CORPUS VERIFICATION PASSED" if args.verify_only else "RAG CORPUS PREPARED"
    )


if __name__ == "__main__":
    main()
