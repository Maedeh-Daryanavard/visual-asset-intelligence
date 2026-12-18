"""Model-free retrieval, embedding contracts and optional local Qdrant tests."""

import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np

from visual_asset_intelligence.rag.index import (
    cache_paths,
    collection_name,
    dense_rank,
    ensure_document_index,
    identity,
    inspect_collection,
    load_vectors,
    open_document_client,
    point_id,
    save_vectors,
)
from visual_asset_intelligence.rag.retrieval import (
    BM25,
    anchor_metrics,
    evaluate_rankings,
    reciprocal_rank_fusion,
)
from visual_asset_intelligence.rag.text_embeddings import (
    DIMENSION,
    aggregate_windows,
    token_windows,
    validate_vectors,
)


def chunks():
    return [
        {"chunk_id": "a", "text": "mountain landscape mountain"},
        {"chunk_id": "b", "text": "database catalog query"},
        {"chunk_id": "c", "text": "landscape garden"},
    ]


def document_index():
    contract = identity({"corpus_sha256": "a" * 64, "chunks": chunks()})
    return contract, np.eye(3, DIMENSION, dtype=np.float32)


class RetrievalTests(unittest.TestCase):
    def test_bm25_relevant_first(self):
        bm25 = BM25(chunks())
        self.assertEqual(bm25.search("Mountain!")[0][0], "a")
        self.assertEqual(bm25.search("DATABASE")[0][0], "b")
        self.assertEqual(bm25.search("unmatched"), [])

    def test_bm25_stable_tie_break(self):
        corpus = [{"chunk_id": i, "text": "same words"} for i in ("z", "a")]
        self.assertEqual([i for i, _ in BM25(corpus).search("same")], ["a", "z"])

    def test_rrf_prefers_shared_candidate(self):
        ranked = reciprocal_rank_fusion(
            [("a", 9.0), ("b", 1.0)], [("c", 1.0), ("b", 0.1)]
        )
        self.assertEqual([i for i, _ in ranked], ["b", "a", "c"])
        with self.assertRaises(ValueError):
            reciprocal_rank_fusion([("a", 1), ("a", 0)])

    def test_anchor_metrics(self):
        ranked = [("a", 1.0), ("b", 0.1), ("c", 0.05)]
        ideal = anchor_metrics(ranked, ["a", "b"], 2)
        self.assertEqual(ideal, dict.fromkeys(("hit", "recall", "mrr", "ndcg"), 1.0))
        result = anchor_metrics(ranked, ["b", "c"], 2)
        self.assertEqual(result["hit"], 1.0)
        self.assertEqual(result["recall"], 0.5)
        self.assertEqual(result["mrr"], 0.5)
        self.assertGreater(result["ndcg"], 0)
        self.assertLess(result["ndcg"], 1)

    def test_unanswerable_is_not_retrieval_recall(self):
        benchmark = {
            "questions": [
                {"id": "q1", "answerable": True, "reference_chunk_ids": ["b"]},
                {"id": "q2", "answerable": False, "reference_chunk_ids": []},
            ]
        }
        result = evaluate_rankings(benchmark, {"q1": [("b", 1.0)], "q2": [("a", 0.8)]})
        self.assertEqual(result["mean"]["5"]["hit"], 1.0)
        self.assertIsNone(result["rows"][1]["metrics"])
        self.assertEqual(result["rows"][1]["top_score"], 0.8)

    def test_reject_duplicate_ranking(self):
        with self.assertRaises(ValueError):
            anchor_metrics([("a", 1), ("a", 0)], ["a"], 5)

    def test_token_windows_keep_all_tokens(self):
        ids = list(range(600))
        windows = token_windows(ids, 254)
        self.assertEqual([len(window) for window in windows], [254, 254, 92])
        self.assertEqual([i for window in windows for i in window], ids)

    def test_weighted_pooling_and_normalization(self):
        vectors = np.eye(3, DIMENSION, dtype=np.float32)
        pooled = aggregate_windows(vectors, [0, 0, 1], [3, 1, 5], 2)
        self.assertEqual(pooled.shape, (2, DIMENSION))
        self.assertEqual(pooled.dtype, np.float32)
        self.assertTrue(np.allclose(pooled[0, :2], np.array([3, 1]) / np.sqrt(10)))
        self.assertTrue(np.allclose(pooled[1], vectors[2]))

    def test_vector_validation(self):
        _, matrix = document_index()
        for bad in (matrix.astype(np.float64), matrix * 2, matrix[:, :-1]):
            with self.subTest(shape=bad.shape, dtype=bad.dtype):
                with self.assertRaises(ValueError):
                    validate_vectors(bad, 3)
        matrix[0, 0] = np.nan
        with self.assertRaises(ValueError):
            validate_vectors(matrix, 3)

    def test_missing_window_rejected(self):
        _, matrix = document_index()
        with self.assertRaises(ValueError):
            aggregate_windows(matrix, [0, 0, 0], [1, 1, 1], 2)

    def test_cache_round_trip_and_corruption(self):
        contract, matrix = document_index()
        audit = {"window_count": 3}
        with tempfile.TemporaryDirectory() as root:
            directory = Path(root)
            save_vectors(directory, contract, matrix, audit)
            loaded, saved_audit = load_vectors(directory, contract)
            self.assertTrue(np.array_equal(loaded, matrix))
            self.assertEqual(saved_audit, audit)
            with self.assertRaises(ValueError):
                save_vectors(directory, contract, matrix, audit)
            vectors, _ = cache_paths(directory, contract)
            with vectors.open("ab") as stream:
                stream.write(b"changed")
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                load_vectors(directory, contract)

    def test_identity_binds_order_and_content(self):
        contract, _ = document_index()
        different = identity({"corpus_sha256": "b" * 64, "chunks": chunks()})
        reordered = identity({"corpus_sha256": "a" * 64, "chunks": chunks()[::-1]})
        self.assertNotEqual(contract["index_sha256"], different["index_sha256"])
        self.assertNotEqual(contract["index_sha256"], reordered["index_sha256"])


@unittest.skipUnless(importlib.util.find_spec("qdrant_client"), "Qdrant unavailable")
class DocumentIndexTests(unittest.TestCase):
    def test_local_index_incremental_and_exact_search(self):
        contract, matrix = document_index()
        with tempfile.TemporaryDirectory() as root:
            client = open_document_client(Path(root))
            try:
                first = ensure_document_index(client, contract, matrix)
                self.assertEqual(first["inserted"], 3)
                second = ensure_document_index(client, contract, matrix)
                self.assertEqual(second["inserted"], 0)
                self.assertEqual(second["existing"], 3)
                self.assertEqual(len(inspect_collection(client, contract, matrix)), 3)
                ranking = dense_rank(client, contract, matrix[1], matrix)
                self.assertEqual(ranking[0][0], "b")
                self.assertAlmostEqual(ranking[0][1], 1.0, places=5)
                client.set_payload(
                    collection_name=collection_name(contract),
                    payload={"unexpected": True},
                    points=[point_id("a")],
                    wait=True,
                )
                with self.assertRaisesRegex(ValueError, "provenance"):
                    inspect_collection(client, contract, matrix)
            finally:
                client.close()

    def test_refuse_non_document_collection(self):
        from qdrant_client import models

        with tempfile.TemporaryDirectory() as root:
            client = open_document_client(Path(root))
            try:
                client.create_collection(
                    collection_name="visual_assets_clip",
                    vectors_config=models.VectorParams(
                        size=512, distance=models.Distance.COSINE
                    ),
                )
            finally:
                client.close()
            with self.assertRaisesRegex(ValueError, "Non-document"):
                open_document_client(Path(root))


if __name__ == "__main__":
    unittest.main()
