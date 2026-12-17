"""Regression metrics for aesthetic and attribute predictions."""

from dataclasses import dataclass

import numpy as np
from scipy.stats import pearsonr, spearmanr


@dataclass(frozen=True)
class RegressionMetrics:
    sample_count: int
    srcc: float | None
    plcc: float | None
    mae: float
    rmse: float
    bias: float


def calculate_regression_metrics(
    ground_truth,
    predictions,
) -> RegressionMetrics:
    reference = np.asarray(
        ground_truth,
        dtype=np.float64,
    )

    predicted = np.asarray(
        predictions,
        dtype=np.float64,
    )

    if reference.ndim != 1 or predicted.ndim != 1:
        raise ValueError("Expected one-dimensional arrays")

    if reference.shape != predicted.shape:
        raise ValueError("Array shape mismatch")

    if reference.size == 0:
        raise ValueError("Empty evaluation arrays")

    if not np.isfinite(reference).all():
        raise ValueError("Invalid ground-truth values")

    if not np.isfinite(predicted).all():
        raise ValueError("Invalid prediction values")

    errors = predicted - reference

    mae = float(np.mean(np.abs(errors)))
    rmse = float(np.sqrt(np.mean(errors**2)))
    bias = float(np.mean(errors))

    srcc = None
    plcc = None

    if reference.size >= 2 and np.ptp(reference) > 0 and np.ptp(predicted) > 0:
        srcc = float(spearmanr(reference, predicted).statistic)

        plcc = float(pearsonr(reference, predicted).statistic)

    return RegressionMetrics(
        sample_count=int(reference.size),
        srcc=srcc,
        plcc=plcc,
        mae=mae,
        rmse=rmse,
        bias=bias,
    )
