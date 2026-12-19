"""Region-level LIME stability and deletion/insertion on a fixed image."""

import math

import numpy as np


def _ranks(values):
    order = np.argsort(values, kind="stable")
    ranks = np.empty(len(values), dtype=float)
    start = 0
    while start < len(values):
        end = start + 1
        while end < len(values) and values[order[end]] == values[order[start]]:
            end += 1
        ranks[order[start:end]] = (start + end - 1) / 2
        start = end
    return ranks


def coefficient_stability(left, right, *, top_k=5):
    """Compare two signed explanations on exactly the same regions."""
    left, right = np.asarray(left, dtype=float), np.asarray(right, dtype=float)
    if (
        left.ndim != 1
        or left.shape != right.shape
        or len(left) < 2
        or not np.isfinite(left).all()
        or not np.isfinite(right).all()
        or top_k < 1
    ):
        raise ValueError("Invalid aligned coefficient vectors.")
    x, y = _ranks(left), _ranks(right)
    x, y = x - x.mean(), y - y.mean()
    divisor = np.linalg.norm(x) * np.linalg.norm(y)
    spearman = float(np.clip(np.dot(x, y) / divisor, -1, 1)) if divisor else None
    scale_l, scale_r = np.max(np.abs(left)), np.max(np.abs(right))
    left_ids = np.flatnonzero(left != 0)
    right_ids = np.flatnonzero(right != 0)
    k = min(top_k, len(left))
    a = set(left_ids[np.argsort(-np.abs(left[left_ids]), kind="stable")[:k]])
    b = set(right_ids[np.argsort(-np.abs(right[right_ids]), kind="stable")[:k]])
    union = a | b
    active = (left != 0) | (right != 0)
    return {
        "spearman_signed": spearman,
        "top_k": k,
        "top_k_absolute_jaccard": len(a & b) / len(union) if union else None,
        "sign_agreement": (
            float(np.mean(np.sign(left[active]) == np.sign(right[active])))
            if np.any(active)
            else None
        ),
        "max_normalized_l1": (
            float(np.mean(np.abs(left / scale_l - right / scale_r)))
            if scale_l and scale_r
            else None
        ),
    }


def curve(order, score_mask, *, steps=4):
    """Evaluate all-on to all-off and inverse curves, using region fractions."""
    order = np.asarray(order)
    n = len(order)
    if (
        n < 2
        or not np.issubdtype(order.dtype, np.integer)
        or not np.array_equal(np.sort(order), np.arange(n))
        or not 1 <= steps <= 12
    ):
        raise ValueError("Invalid region permutation or curve resolution.")
    counts = sorted({round(i * n / steps) for i in range(steps + 1)})
    points = []
    for count in counts:
        mask = np.zeros(n, dtype=np.uint8)
        mask[order[:count]] = 1
        insertion = float(score_mask(mask))
        deletion = float(score_mask(1 - mask))
        if not math.isfinite(insertion) or not math.isfinite(deletion):
            raise ValueError("Non-finite curve score.")
        points.append(
            {
                "regions_changed": count,
                "fraction": count / n,
                "deletion": deletion,
                "insertion": insertion,
            }
        )

    def auc(key):
        return math.fsum(
            (b["fraction"] - a["fraction"]) * (a[key] + b[key]) / 2
            for a, b in zip(points[:-1], points[1:], strict=True)
        )

    return {
        "region_order": order.tolist(),
        "points": points,
        "deletion_auc": auc("deletion"),
        "insertion_auc": auc("insertion"),
    }


def evaluate_curves(coefficients, score_mask, random_orders, *, steps=4):
    """Signed positive-first experiment versus fixed random controls."""
    coefficients = np.asarray(coefficients, dtype=float)
    if coefficients.ndim != 1 or not np.isfinite(coefficients).all():
        raise ValueError("Invalid coefficient vector.")
    if not random_orders:
        raise ValueError("At least one random ordering is required.")
    ranked = curve(np.argsort(-coefficients, kind="stable"), score_mask, steps=steps)
    random = [curve(order, score_mask, steps=steps) for order in random_orders]
    if any(len(row["region_order"]) != len(coefficients) for row in random):
        raise ValueError("Random control has a different region count.")
    deletion = math.fsum(row["deletion_auc"] for row in random) / len(random)
    insertion = math.fsum(row["insertion_auc"] for row in random) / len(random)
    return {
        "ranked": ranked,
        "random": random,
        "random_mean_deletion_auc": deletion,
        "random_mean_insertion_auc": insertion,
        "deletion_advantage": deletion - ranked["deletion_auc"],
        "insertion_advantage": ranked["insertion_auc"] - insertion,
    }
