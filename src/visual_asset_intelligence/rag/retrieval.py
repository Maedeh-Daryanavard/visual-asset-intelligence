"""Deterministic lexical baseline, fusion and binary anchor metrics."""

import math
import re
from collections import Counter

_TOKEN = re.compile(r"[a-z0-9]+")
CUTOFFS = (1, 3, 5, 10)


def terms(value):
    return _TOKEN.findall(value.casefold())


class BM25:
    """Small English lexical baseline; no tuning on the reference questions."""

    def __init__(self, chunks):
        self.ids = [chunk["chunk_id"] for chunk in chunks]
        if not self.ids or len(set(self.ids)) != len(self.ids):
            raise ValueError("Expected unique document chunks.")
        self.counters = [Counter(terms(chunk["text"])) for chunk in chunks]
        self.lengths = [sum(counts.values()) for counts in self.counters]
        self.avg_length = sum(self.lengths) / len(self.lengths)
        if self.avg_length == 0:
            raise ValueError("No searchable lexical terms.")
        self.df = Counter()
        for counts in self.counters:
            self.df.update(counts.keys())

    def search(self, question):
        query = set(terms(question))
        result = []
        for chunk_id, counts, length in zip(
            self.ids, self.counters, self.lengths, strict=True
        ):
            score = 0.0
            for term in sorted(query):
                frequency = counts[term]
                if not frequency:
                    continue
                df = self.df[term]
                idf = math.log1p((len(self.ids) - df + 0.5) / (df + 0.5))
                denominator = frequency + 1.5 * (0.25 + 0.75 * length / self.avg_length)
                score += idf * frequency * 2.5 / denominator
            if score > 0:
                result.append((chunk_id, score))
        return sorted(result, key=lambda row: (-row[1], row[0]))


def reciprocal_rank_fusion(*rankings):
    """Equal-weight fusion with fixed RRF constant 60."""
    scores = {}
    for ranking in rankings:
        seen = set()
        for rank, (chunk_id, _) in enumerate(ranking, start=1):
            if chunk_id in seen:
                raise ValueError("Ranking contains duplicate chunk IDs.")
            seen.add(chunk_id)
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (60 + rank)
    return sorted(scores.items(), key=lambda row: (-row[1], row[0]))


def anchor_metrics(ranking, references, k):
    """Binary chunk-level relevance; references include overlapping matches."""
    if type(k) is not int or k <= 0 or not references:
        raise ValueError("Positive k and nonempty references required.")
    relevant = set(references)
    ids = [chunk_id for chunk_id, _ in ranking]
    if len(set(ids)) != len(ids):
        raise ValueError("Ranking contains duplicate chunk IDs.")
    binary = [int(chunk_id in relevant) for chunk_id in ids[:k]]
    hits = sum(binary)
    dcg = sum(value / math.log2(rank + 2) for rank, value in enumerate(binary))
    ideal = sum(1 / math.log2(rank + 2) for rank in range(min(k, len(relevant))))
    return {
        "hit": float(hits > 0),
        "recall": hits / len(relevant),
        "mrr": next((1.0 / i for i, value in enumerate(binary, 1) if value), 0.0),
        "ndcg": dcg / ideal,
    }


def evaluate_rankings(benchmark, rankings, *, cutoff=5):
    rows = []
    for case in benchmark["questions"]:
        ranked = rankings[case["id"]]
        references = case["reference_chunk_ids"]
        metrics = (
            {str(k): anchor_metrics(ranked, references, k) for k in CUTOFFS}
            if case["answerable"]
            else None
        )
        rows.append(
            {
                "id": case["id"],
                "answerable": case["answerable"],
                "ranked": [{"chunk_id": i, "score": s} for i, s in ranked[:cutoff]],
                "metrics": metrics,
                "top_score": ranked[0][1] if ranked else None,
            }
        )
    answered = [row for row in rows if row["answerable"]]
    if not answered:
        raise ValueError("Expected answerable benchmark cases.")
    average = {
        str(k): {
            metric: (
                sum(row["metrics"][str(k)][metric] for row in answered) / len(answered)
            )
            for metric in ("hit", "recall", "mrr", "ndcg")
        }
        for k in CUTOFFS
    }
    return {"answerable_count": len(answered), "mean": average, "rows": rows}
