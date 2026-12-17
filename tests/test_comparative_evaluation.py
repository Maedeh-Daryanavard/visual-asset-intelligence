"""Tests for comparative evaluation safeguards and paired aggregation."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from visual_asset_intelligence.evaluation.comparative import (
    WEIGHTS,
    opposite_profile_effects,
    paired_deltas,
    read_verified_json,
    summarize,
    validate_ranking,
    without_criterion,
)


def metric_row(method, query="q1", profile="color-high", scene="plant", value=0.5):
    return {
        "cohort": "paired_hybrid",
        "method": method,
        "query_id": query,
        "profile": profile,
        "scene": scene,
        "k": 5,
        "metrics": {"ndcg": value, "preference_match": value, "diversity": None},
    }


class TestComparativeEvaluation(unittest.TestCase):
    def test_remove_preference_preserves_ratios(self):
        full = WEIGHTS["M6"]
        control = WEIGHTS["M6-no-preference"]
        self.assertAlmostEqual(sum(control), 1.0)
        self.assertEqual(control[3], 0.0)
        self.assertAlmostEqual(control[0] / control[1], full[0] / full[1])

    def test_remove_aesthetic_and_context(self):
        self.assertEqual(WEIGHTS["M6-no-aesthetic"][1], 0.0)
        self.assertEqual(WEIGHTS["M6-no-context"][2], 0.0)
        for name in ("M6-no-context", "M6-no-aesthetic"):
            self.assertAlmostEqual(sum(WEIGHTS[name]), 1.0)

    def test_remove_only_criterion_fails(self):
        with self.assertRaises(ValueError):
            without_criterion((1.0, 0.0, 0.0, 0.0), 0)

    def test_valid_ranking(self):
        validate_ranking(["b", "a"], {"a": 0.0, "b": 1.0}, 2)

    def test_short_ranking(self):
        with self.assertRaisesRegex(ValueError, "Expected"):
            validate_ranking(["a"], {"a", "b"}, 2)

    def test_duplicate_ranking(self):
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            validate_ranking(["a", "a"], {"a", "b"}, 2)

    def test_unknown_or_self_candidate(self):
        with self.assertRaisesRegex(ValueError, "ineligible"):
            validate_ranking(["query", "a"], {"a", "b"}, 2)

    def test_checksum(self):
        data = {"queries": ["q1", "q2"], "version": "1.0"}
        encoded = json.dumps(data, sort_keys=True, separators=(",", ":"))
        data["digest"] = hashlib.sha256(encoded.encode()).hexdigest()
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "reference.json"
            path.write_text(json.dumps(data), encoding="utf-8")
            self.assertEqual(read_verified_json(path, "digest"), data)
            data["version"] = "2.0"
            path.write_text(json.dumps(data), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Checksum"):
                read_verified_json(path, "digest")

    def test_summary_separates_profiles_and_cohorts(self):
        rows = [
            metric_row("M1", value=0.4),
            metric_row("M1", query="q2", value=0.8),
            metric_row("M1", profile="color-low"),
            {**metric_row("M1"), "cohort": "native_visual"},
        ]
        report = summarize(rows)
        self.assertEqual(len(report), 3)
        group = next(
            row
            for row in report
            if row["cohort"] == "paired_hybrid" and row["profile"] == "color-high"
        )
        self.assertEqual(group["query_count"], 2)
        self.assertAlmostEqual(group["metrics"]["ndcg"], 0.6)
        self.assertIsNone(group["metrics"]["diversity"])

    def test_summary_excludes_other_queries_only(self):
        rows = [
            metric_row("M1", scene="other", value=0.0),
            metric_row("M1", query="q2", value=0.8),
        ]
        report = summarize(rows, exclude_other=True)
        self.assertEqual(report[0]["query_count"], 1)
        self.assertAlmostEqual(report[0]["metrics"]["ndcg"], 0.8)

    def test_duplicate_metric_row_fails(self):
        row = metric_row("M1")
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            summarize([row, row])

    def test_paired_deltas(self):
        rows = [metric_row("M6", value=0.8)]
        for control in ("M5", "M6-no-preference", "M6-no-aesthetic", "M6-no-context"):
            rows.append(metric_row(control, value=0.5))
        deltas = paired_deltas(rows)
        self.assertEqual(len(deltas), 4)
        for item in deltas:
            self.assertEqual(item["query_count"], 1)
            self.assertAlmostEqual(item["mean_delta"]["preference_match"], 0.3)
            self.assertNotIn("diversity", item["mean_delta"])

    def test_missing_paired_control_fails(self):
        with self.assertRaisesRegex(ValueError, "Missing paired control"):
            paired_deltas([metric_row("M6")])

    def test_opposite_profile_effects(self):
        rows = [
            metric_row("M6", profile="color-high", value=0.8),
            metric_row("M6", profile="color-low", value=0.6),
        ]
        effect = opposite_profile_effects(rows)[0]
        self.assertAlmostEqual(effect["mean_reference_attribute_difference"], 0.4)
        self.assertEqual(effect["positive_direction_count"], 1)


def test_shared_pool_with_real_rerankers(monkeypatch):
    """Use real fusion/reranking; mock only vector and text retrieval."""
    import importlib
    from types import SimpleNamespace

    import pytest

    for dependency in (
        "numpy",
        "qdrant_client",
        "sqlalchemy",
        "torch",
        "torchvision",
        "transformers",
    ):
        pytest.importorskip(dependency)

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    runner = importlib.import_module("scripts.evaluate_comparative")
    from visual_asset_intelligence.evaluation.profiles import build_evaluation_profiles
    from visual_asset_intelligence.retrieval.semantic_search import SemanticSearchEngine
    from visual_asset_intelligence.retrieval.visual_search import VisualSearchEngine
    from visual_asset_intelligence.schemas.retrieval import SearchResult

    all_ids = [f"{i:064x}" for i in range(1, 62)]
    query_id = all_ids[-1]
    eligible = all_ids[:-1]
    relevance = {asset_id: float(i % 2 == 0) for i, asset_id in enumerate(eligible)}
    visual = eligible[:50]
    semantic = list(reversed(eligible))[:50]
    observed = []

    def make_results(ids):
        return SimpleNamespace(
            results=[
                SearchResult(
                    asset_id=asset_id,
                    filename=f"{i}.jpg",
                    score=1.0 - i / 100,
                    model_name="test",
                )
                for i, asset_id in enumerate(ids)
            ]
        )

    def search_visual(self, **kwargs):
        observed.append(kwargs)
        return make_results(visual)

    def search_semantic(self, request, **kwargs):
        assert request.top_k == 50
        observed.append(kwargs)
        return make_results(semantic)

    monkeypatch.setattr(VisualSearchEngine, "search_vector", search_visual)
    monkeypatch.setattr(SemanticSearchEngine, "search", search_semantic)
    manager = SimpleNamespace(
        dinov2_store=SimpleNamespace(get_vector=lambda _: [0.0] * 384),
        clip_store=SimpleNamespace(),
        lock=None,
    )
    profiles = build_evaluation_profiles()
    names = {
        preference.attribute_name
        for profile in profiles.values()
        for preference in profile.preferences
    }
    predictions = {
        asset_id: (0.5 + i / 200, "plant" if i % 2 == 0 else "animal", 0.9)
        for i, asset_id in enumerate(eligible)
    }
    attributes = {
        asset_id: {name: i / 100 for name in names}
        for i, asset_id in enumerate(eligible)
    }
    query = {
        "query_id": "hybrid-plant-test",
        "modality": "hybrid",
        "target_scene": "plant",
        "asset_id": query_id,
        "query_text": "A photograph of plants",
        "exclude_self": True,
    }
    rankings, pool = runner.rank_query(
        manager, query, relevance, predictions, attributes, profiles
    )
    assert len(observed) == 2
    for call in observed:
        assert set(call["allowed_asset_ids"]) == set(eligible)
        assert call["exclude_asset_id"] == query_id
    assert len(pool) == 50
    assert len(rankings) == 24
    for (method, _), ids in rankings.items():
        assert len(set(ids)) == 20
        assert query_id not in ids
        assert set(ids).issubset(pool if method not in {"M1", "M2"} else eligible)
