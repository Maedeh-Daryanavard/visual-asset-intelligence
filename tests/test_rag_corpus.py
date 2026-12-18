"""Model-free corpus, source provenance and benchmark integrity checks."""

import copy
import json
import tempfile
import unittest
from pathlib import Path

from visual_asset_intelligence.rag.benchmark import resolve_benchmark
from visual_asset_intelligence.rag.corpus import (
    MAX_DOCUMENT_BYTES,
    bounded_text,
    build_corpus,
    chunk_text,
    digest,
    load_source_names,
    read_json,
    verify_corpus,
    write_json,
)


class RagCorpusTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root / "docs").mkdir()
        self.source = "docs/guide.md"
        self.text = "# Guide\n" + ("A visible tree. Evidence: sky.\n" * 50)
        self.path = self.root / self.source
        self.path.write_bytes(self.text.encode("utf-8"))
        self.config = {"max_chars": 256, "overlap_chars": 70}

    def build(self, names=None, **config):
        return build_corpus(
            self.root, names or [self.source], **(config or self.config)
        )

    def test_exact_chunk_and_line_provenance(self):
        corpus = self.build()
        covered = set()
        for chunk in corpus["chunks"]:
            start, end = chunk["char_start"], chunk["char_end"]
            self.assertEqual(chunk["text"], self.text[start:end])
            self.assertEqual(chunk["source_sha256"], digest(self.text))
            self.assertEqual(chunk["line_start"], self.text.count("\n", 0, start) + 1)
            self.assertEqual(chunk["line_end"], self.text.count("\n", 0, end - 1) + 1)
            self.assertLessEqual(end - start, 256)
            covered.update(range(start, end))
        self.assertTrue(
            all(i in covered for i, char in enumerate(self.text) if not char.isspace())
        )
        self.assertEqual(len(corpus["chunks"]), corpus["documents"][0]["chunk_count"])
        self.assertEqual(
            len({chunk["chunk_id"] for chunk in corpus["chunks"]}),
            len(corpus["chunks"]),
        )

    def test_cross_platform_newlines_and_input_order(self):
        other = self.root / "docs/notes.txt"
        other.write_bytes(b"Notes\nabc\n")
        before = self.build([self.source, "docs/notes.txt"])
        self.path.write_bytes(self.text.replace("\n", "\r\n").encode())
        other.write_bytes(b"\xef\xbb\xbfNotes\r\nabc\r\n")
        after = self.build(["docs/notes.txt", self.source])
        self.assertEqual(before, after)

    def test_source_has_distinct_identity_even_with_same_text(self):
        (self.root / "docs/copy.txt").write_bytes(self.path.read_bytes())
        corpus = self.build([self.source, "docs/copy.txt"])
        ids = {}
        for chunk in corpus["chunks"]:
            ids.setdefault(chunk["source"], set()).add(chunk["chunk_id"])
        self.assertFalse(ids[self.source] & ids["docs/copy.txt"])

    def test_hard_cap_long_word_and_whitespace(self):
        text = " " * 300 + "x" * 900 + "\n"
        spans = list(chunk_text(text, max_chars=256, overlap_chars=0))
        self.assertEqual(sum(end - start for start, end in spans), 900)
        self.assertTrue(all(0 < end - start <= 256 for start, end in spans))

    def test_overlap_config_changes_corpus_identity(self):
        self.assertNotEqual(
            self.build()["corpus_sha256"],
            self.build(max_chars=256, overlap_chars=0)["corpus_sha256"],
        )

    def test_invalid_chunk_configuration(self):
        for size, overlap in ((0, 0), (256, 200), (True, 0), (256, -1), (1601, 0)):
            with self.subTest(size=size, overlap=overlap):
                with self.assertRaises(ValueError):
                    list(chunk_text(self.text, max_chars=size, overlap_chars=overlap))

    def test_reject_unsafe_paths(self):
        for name in (
            "../guide.md",
            "/guide.md",
            "docs/../guide.md",
            "docs//guide.md",
            "docs\\guide.md",
            "C:/guide.md",
            ".git/notes.txt",
            "docs/.secret.txt",
            "docs/guide.md:stream",
            "docs/config.json",
        ):
            with self.subTest(name=name), self.assertRaises(ValueError):
                self.build([name])

    def test_reject_duplicate_paths(self):
        with self.assertRaises(ValueError):
            self.build([self.source, self.source.upper()])

    def test_symlink_rejected_when_supported(self):
        link = self.root / "linked.md"
        try:
            link.symlink_to(self.path)
        except (OSError, NotImplementedError):
            self.skipTest("Symbolic link creation is not supported.")
        with self.assertRaises(ValueError):
            self.build(["linked.md"])

    def test_reject_invalid_or_empty_input(self):
        for value in (b"\x00bad", b"\xff", b"\n  \t"):
            self.path.write_bytes(value)
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.build()

    def test_reject_oversized_input(self):
        self.path.write_bytes(b"a" * (MAX_DOCUMENT_BYTES + 1))
        with self.assertRaises(ValueError):
            bounded_text(self.path, MAX_DOCUMENT_BYTES)

    def test_verify_reject_tampered_chunk_and_stale_document(self):
        corpus = self.build()
        self.assertEqual(
            verify_corpus(corpus, self.root, [self.source], **self.config), corpus
        )
        modified = copy.deepcopy(corpus)
        modified["chunks"][0]["line_start"] += 1
        with self.assertRaises(ValueError):
            verify_corpus(modified, self.root, [self.source], **self.config)
        self.path.write_text("New text", encoding="utf-8")
        with self.assertRaises(ValueError):
            verify_corpus(corpus, self.root, [self.source], **self.config)

    def test_atomic_json_roundtrip_and_duplicate_keys(self):
        output = self.root / "outputs/corpus.json"
        corpus = self.build()
        write_json(output, corpus)
        before = output.read_bytes()
        write_json(output, self.build())
        self.assertEqual(before, output.read_bytes())
        self.assertEqual(corpus, read_json(output))
        output.write_bytes(b'{"sources":[],"sources":[]}')
        with self.assertRaises(ValueError):
            read_json(output)

    def test_source_allowlist_validation(self):
        source_file = self.root / "sources.json"
        source_file.write_text(json.dumps({"sources": [self.source]}), encoding="utf-8")
        self.assertEqual(load_source_names(source_file), [self.source])
        source_file.write_text(
            json.dumps({"sources": [self.source, self.source.upper()]}),
            encoding="utf-8",
        )
        with self.assertRaises(ValueError):
            load_source_names(source_file)

    def test_benchmark_resolves_exact_anchor_and_no_answer(self):
        corpus = self.build()
        question = {
            "id": "tree",
            "question": "What is visible?",
            "source": self.source,
            "anchor": "A visible tree.",
        }
        absent = {
            "id": "missing",
            "question": "What is the temperature?",
            "source": None,
            "anchor": None,
        }
        specification = {"questions": [question, absent]}
        result = resolve_benchmark(corpus, specification)
        self.assertEqual(result, resolve_benchmark(corpus, specification))
        matched, unknown = result["questions"]
        self.assertTrue(matched["answerable"])
        self.assertTrue(matched["reference_chunk_ids"])
        references = set(matched["reference_chunk_ids"])
        for chunk in corpus["chunks"]:
            self.assertEqual(
                chunk["chunk_id"] in references, question["anchor"] in chunk["text"]
            )
        self.assertFalse(unknown["answerable"])
        self.assertEqual(unknown["reference_chunk_ids"], [])

    def test_benchmark_rejects_missing_anchor_and_duplicate_case(self):
        corpus = self.build()
        question = {
            "id": "wrong",
            "question": "What is visible?",
            "source": self.source,
            "anchor": "Not present in the document.",
        }
        with self.assertRaises(ValueError):
            resolve_benchmark(corpus, {"questions": [question]})
        question["anchor"] = "A visible tree."
        with self.assertRaises(ValueError):
            resolve_benchmark(corpus, {"questions": [question, question]})
