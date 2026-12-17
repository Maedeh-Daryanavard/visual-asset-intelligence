"""Controlled comparative evaluation: shared budgets, checks and aggregation."""

import hashlib
import json
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from statistics import mean

CUTOFFS = (1, 5, 10, 20)
CANDIDATE_K = 50
RRF_K = 60

WEIGHTS = {
    "M4": (0.75, 0.25, 0.0, 0.0),
    "M5": (0.60, 0.25, 0.15, 0.0),
    "M6": (0.45, 0.20, 0.15, 0.20),
}


def without_criterion(weights, index):
    """Remove a criterion while preserving the ratios of the remaining ones."""
    remaining = [0.0 if i == index else w for i, w in enumerate(weights)]
    total = sum(remaining)
    if total <= 0:
        raise ValueError("No remaining criteria")
    return tuple(value / total for value in remaining)


WEIGHTS["M6-no-preference"] = without_criterion(WEIGHTS["M6"], 3)
WEIGHTS["M6-no-aesthetic"] = without_criterion(WEIGHTS["M6"], 1)
WEIGHTS["M6-no-context"] = without_criterion(WEIGHTS["M6"], 2)


def read_verified_json(path: Path, digest_key: str) -> dict:
    """Validate the canonical checksum produced by reference preparation."""
    data = json.loads(path.read_text(encoding="utf-8"))
    digest = data.pop(digest_key)
    canonical = json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False)
    if hashlib.sha256(canonical.encode("utf-8")).hexdigest() != digest:
        raise ValueError(f"Checksum mismatch: {path}")
    data[digest_key] = digest
    return data


def validate_ranking(
    ids: Sequence[str],
    eligible: Mapping[str, float] | set[str],
    expected_count: int,
) -> None:
    """Reject short rankings, duplicate IDs and candidates outside the corpus."""
    if len(ids) != expected_count:
        raise ValueError(f"Expected {expected_count} results, found {len(ids)}")
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate ranked IDs")
    if not set(ids).issubset(eligible):
        raise ValueError("Ranking contains an ineligible asset")


def summarize(rows: list[dict], *, exclude_other: bool = False) -> list[dict]:
    """Macro-average per-query metrics, keeping cohorts and profiles separate."""
    groups = defaultdict(list)

    for row in rows:
        if exclude_other and row["scene"] == "other":
            continue
        key = (row["cohort"], row["method"], row["profile"], row["k"])
        groups[key].append(row)

    summaries = []

    for key, group in sorted(groups.items()):
        cohort, method, profile, k = key
        query_ids = [row["query_id"] for row in group]
        if len(set(query_ids)) != len(query_ids):
            raise ValueError("Duplicate query in metric aggregation")

        metric_names = set(group[0]["metrics"])
        if any(set(row["metrics"]) != metric_names for row in group):
            raise ValueError("Inconsistent metric fields")

        metrics = {}
        for name in sorted(metric_names):
            values = [
                row["metrics"][name]
                for row in group
                if row["metrics"][name] is not None
            ]
            metrics[name] = mean(values) if values else None

        summaries.append(
            {
                "cohort": cohort,
                "method": method,
                "profile": profile,
                "k": k,
                "query_count": len(group),
                "metrics": metrics,
            }
        )

    return summaries


def paired_deltas(rows: list[dict], *, exclude_other: bool = False) -> list[dict]:
    """Compare M6 with staged and fixed-ratio controls for identical queries."""
    paired = [r for r in rows if r["cohort"] == "paired_hybrid"]
    index = {(r["query_id"], r["method"], r["profile"], r["k"]): r for r in paired}
    if len(index) != len(paired):
        raise ValueError("Duplicate paired metric row")

    groups = defaultdict(list)
    for row in paired:
        if row["method"] != "M6" or not row["profile"]:
            continue
        if exclude_other and row["scene"] == "other":
            continue
        for control in (
            "M5",
            "M6-no-preference",
            "M6-no-aesthetic",
            "M6-no-context",
        ):
            key = (row["query_id"], control, row["profile"], row["k"])
            if key not in index:
                raise ValueError(f"Missing paired control: {key}")
            baseline = index[key]
            delta = {
                name: value - baseline["metrics"][name]
                for name, value in row["metrics"].items()
                if value is not None and baseline["metrics"][name] is not None
            }
            groups[(control, row["profile"], row["k"])].append(delta)

    result = []
    for (control, profile, k), group in sorted(groups.items()):
        names = sorted({name for row in group for name in row})
        result.append(
            {
                "control": control,
                "profile": profile,
                "k": k,
                "query_count": len(group),
                "mean_delta": {
                    name: mean(row[name] for row in group if name in row)
                    for name in names
                },
            }
        )
    return result


def opposite_profile_effects(rows: list[dict]) -> list[dict]:
    """Estimate high-minus-low normalized reference attributes, not predictions.

    Canonical profiles have equal importance and complementary targets 1 and 0,
    so high-match + low-match - 1 equals the reference high-minus-low mean.
    """
    full = {
        (row["query_id"], row["profile"], row["k"]): row
        for row in rows
        if row["cohort"] == "paired_hybrid" and row["method"] == "M6"
    }
    groups = defaultdict(list)
    for (query, profile, k), row in full.items():
        if not profile.endswith("-high"):
            continue
        group = profile.removesuffix("-high")
        low = full[(query, f"{group}-low", k)]
        difference = (
            row["metrics"]["preference_match"]
            + low["metrics"]["preference_match"]
            - 1.0
        )
        groups[(group, k)].append(difference)
    return [
        {
            "attribute_group": group,
            "k": k,
            "query_count": len(values),
            "mean_reference_attribute_difference": mean(values),
            "positive_direction_count": sum(value > 1e-8 for value in values),
        }
        for (group, k), values in sorted(groups.items())
    ]
