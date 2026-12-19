"""Bounded regression LIME for a fixed-scene image predictor.

The model is called on full-resolution RGB perturbations using its own
preprocessing. A single set of predictions supports all regression outputs.
"""

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass

import numpy as np
from PIL import Image

MAX_PIXELS = 4_000_000
MAX_REGIONS = 96
MAX_SAMPLES = 512
METHOD = "visual_lime_weighted_ridge_v1"


@dataclass(frozen=True)
class LimeEvidence:
    segments: np.ndarray
    masks: np.ndarray
    predictions: np.ndarray
    weights: np.ndarray
    fit_count: int
    targets: tuple[str, ...]
    coefficients: np.ndarray
    intercepts: np.ndarray
    metrics: dict


def _validate_rgb(rgb):
    if (
        rgb.ndim != 3
        or rgb.shape[2] != 3
        or rgb.dtype != np.uint8
        or min(rgb.shape[:2]) < 8
        or rgb.shape[0] * rgb.shape[1] > MAX_PIXELS
    ):
        raise ValueError("Expected uint8 RGB, at least 8x8, at most 4M pixels.")


def segment_image(
    rgb: np.ndarray, *, requested: int = 24, method: str = "slic"
) -> np.ndarray:
    """Segment a bounded preview and map region IDs back to input pixels."""
    _validate_rgb(rgb)
    if not 8 <= requested <= 64:
        raise ValueError("Requested regions must be between 8 and 64.")
    preview = Image.fromarray(rgb)
    preview.thumbnail((336, 336), Image.Resampling.BILINEAR)
    w, h = preview.size
    if method == "slic":
        from skimage.segmentation import slic

        labels = slic(
            np.asarray(preview),
            n_segments=requested,
            compactness=10.0,
            sigma=0,
            start_label=0,
            channel_axis=-1,
            enforce_connectivity=True,
            convert2lab=True,
        )
    elif method == "grid":
        # Explicit deterministic alternative, not a SLIC superpixel algorithm.
        rows = min(h, max(1, round(math.sqrt(requested * h / w))))
        cols = min(w, max(1, round(requested / rows)))
        row_ids = np.arange(h) * rows // h
        col_ids = np.arange(w) * cols // w
        labels = row_ids[:, None] * cols + col_ids[None, :]
    else:
        raise ValueError("Unknown segmentation method.")
    mapped = np.asarray(
        Image.fromarray(np.asarray(labels, dtype=np.int32)).resize(
            (rgb.shape[1], rgb.shape[0]), Image.Resampling.NEAREST
        )
    )
    unique = np.unique(mapped)
    if not 2 <= len(unique) <= MAX_REGIONS:
        raise ValueError("Segmentation must produce 2–96 nonempty regions.")
    return np.searchsorted(unique, mapped).astype(np.int32)


def _validate_segments(rgb, segments):
    if segments.shape != rgb.shape[:2] or not np.issubdtype(segments.dtype, np.integer):
        raise ValueError("Invalid segmentation dimensions or type.")
    ids = np.unique(segments)
    if not 2 <= len(ids) <= MAX_REGIONS or not np.array_equal(ids, np.arange(len(ids))):
        raise ValueError("Expected contiguous nonempty region IDs starting at zero.")
    return len(ids)


def region_baseline(rgb: np.ndarray, segments: np.ndarray, mode: str) -> np.ndarray:
    """Create constant region-mean or neutral gray RGB replacement colors."""
    _validate_rgb(rgb)
    n = _validate_segments(rgb, segments)
    if mode == "gray":
        return np.full_like(rgb, 128)
    if mode != "region_mean":
        raise ValueError("Unknown perturbation baseline.")
    ids = segments.ravel()
    counts = np.bincount(ids, minlength=n)
    palette = np.stack(
        [
            np.bincount(ids, weights=rgb[:, :, c].ravel(), minlength=n) / counts
            for c in range(3)
        ],
        axis=1,
    )
    return np.rint(palette).clip(0, 255).astype(np.uint8)[segments]


def perturb(rgb, segments, baseline, mask):
    """Retain original pixels for enabled regions, replace the others."""
    return np.where(mask[segments, None] != 0, rgb, baseline)


def sample_masks(n: int, samples: int, seed: int) -> tuple[np.ndarray, int]:
    """Unique reproducible binary masks, with an independent test partition."""
    if not 2 <= n <= MAX_REGIONS or not 32 <= samples <= MAX_SAMPLES:
        raise ValueError("Unsupported region or sample count.")
    fit_count = samples - max(16, samples // 4)
    if samples > 2**n or fit_count < 2 * n + 2:
        raise ValueError(
            "Too few train masks for regions, or too many unique masks requested. "
            "Adjust --regions or --samples."
        )
    if not 0 <= seed <= 2**32 - 1:
        raise ValueError("Seed must be an unsigned 32-bit integer.")
    rng = np.random.default_rng(seed)
    rows = [np.ones(n, dtype=np.uint8), np.zeros(n, dtype=np.uint8)]
    seen = {row.tobytes() for row in rows}
    # Rejection sampling is bounded, including small near-exhausted mask spaces.
    for _ in range(samples * 200):
        if len(rows) == samples:
            break
        row = rng.integers(0, 2, n, dtype=np.uint8)
        key = row.tobytes()
        if key not in seen:
            seen.add(key)
            rows.append(row)
    if len(rows) != samples:
        raise ValueError("Could not sample enough unique perturbations.")
    return np.stack(rows), fit_count


def local_weights(masks: np.ndarray, kernel_width: float = 0.25) -> np.ndarray:
    """LIME exponential kernel over cosine distance to the all-on mask."""
    if not math.isfinite(kernel_width) or not 0 < kernel_width <= 1:
        raise ValueError("Invalid kernel width.")
    distance = 1.0 - np.sqrt(masks.mean(axis=1))
    return np.exp(-0.5 * (distance / kernel_width) ** 2)


def _metrics(observed, estimated, weights):
    errors = observed - estimated
    mean = np.average(observed, weights=weights)
    variance = float(np.sum(weights * (observed - mean) ** 2))
    squared_error = float(np.sum(weights * errors**2))
    return {
        "weighted_mae": float(np.average(np.abs(errors), weights=weights)),
        "weighted_r2": 1.0 - squared_error / variance if variance > 1e-14 else None,
    }


def fit_surrogate(masks, predictions, weights, fit_count, *, alpha=0.1):
    """Multi-output weighted ridge with an unpenalized intercept."""
    if not math.isfinite(alpha) or not 0 < alpha <= 100:
        raise ValueError("Invalid ridge penalty.")
    design = np.column_stack((np.ones(len(masks)), masks))
    train = design[:fit_count]
    root = np.sqrt(weights[:fit_count])[:, None]
    # Augmented least squares avoids normal-equation conditioning issues.
    penalty = np.eye(design.shape[1]) * math.sqrt(alpha)
    penalty[0, 0] = 0.0
    lhs = np.vstack((train * root, penalty))
    rhs = np.vstack(
        (
            predictions[:fit_count] * root,
            np.zeros((design.shape[1], predictions.shape[1])),
        )
    )
    beta = np.linalg.lstsq(lhs, rhs, rcond=None)[0]
    return beta[0], beta[1:], design @ beta


def explain_image(
    rgb: np.ndarray,
    segments: np.ndarray,
    predict: Callable[[Image.Image], Mapping[str, float]],
    *,
    samples: int = 128,
    seed: int = 42,
    baseline_mode: str = "region_mean",
    kernel_width: float = 0.25,
    alpha: float = 0.1,
) -> LimeEvidence:
    """Fit local surrogates after strictly validating each real prediction."""
    _validate_rgb(rgb)
    n = _validate_segments(rgb, segments)
    masks, fit_count = sample_masks(n, samples, seed)
    weights = local_weights(masks, kernel_width)
    if not math.isfinite(alpha) or not 0 < alpha <= 100:
        raise ValueError("Invalid ridge penalty.")
    baseline = region_baseline(rgb, segments, baseline_mode)
    rows = []
    targets = ()
    for mask in masks:
        result = predict(Image.fromarray(perturb(rgb, segments, baseline, mask)))
        if not rows:
            targets = tuple(result)
            if not 1 <= len(targets) <= 12:
                raise ValueError("Expected 1–12 predictor targets.")
        if set(result) != set(targets):
            raise ValueError("Prediction target keys changed.")
        row = [float(result[key]) for key in targets]
        if not all(math.isfinite(value) for value in row):
            raise ValueError("Non-finite model prediction.")
        rows.append(row)
    values = np.asarray(rows, dtype=np.float64)
    intercepts, coefficients, estimated = fit_surrogate(
        masks, values, weights, fit_count, alpha=alpha
    )
    metrics = {}
    for j, name in enumerate(targets):
        metrics[name] = {
            "original_prediction": float(values[0, j]),
            "all_off_prediction": float(values[1, j]),
            "surrogate_original": float(estimated[0, j]),
            "original_absolute_error": float(abs(estimated[0, j] - values[0, j])),
            "train": _metrics(
                values[:fit_count, j], estimated[:fit_count, j], weights[:fit_count]
            ),
            "heldout": _metrics(
                values[fit_count:, j], estimated[fit_count:, j], weights[fit_count:]
            ),
        }
    return LimeEvidence(
        segments,
        masks,
        values,
        weights,
        fit_count,
        targets,
        coefficients,
        intercepts,
        metrics,
    )


def render_overlay(rgb, segments, coefficients) -> Image.Image:
    """Signed score coefficients: green positive, red negative, neutral zero."""
    scale = float(np.max(np.abs(coefficients)))
    if scale == 0:
        return Image.fromarray(rgb.copy())
    effects = coefficients[segments] / scale
    positive = np.array([34, 197, 94])
    negative = np.array([239, 68, 68])
    tint = np.where(effects[:, :, None] >= 0, positive, negative)
    strength = 0.65 * np.abs(effects[:, :, None])
    mixed = np.rint(rgb * (1 - strength) + tint * strength)
    return Image.fromarray(mixed.clip(0, 255).astype(np.uint8))


def render_boundaries(rgb, segments) -> Image.Image:
    edges = np.zeros(segments.shape, dtype=bool)
    edges[1:] |= segments[1:] != segments[:-1]
    edges[:, 1:] |= segments[:, 1:] != segments[:, :-1]
    output = rgb.copy()
    output[edges] = (255, 215, 0)
    return Image.fromarray(output)
