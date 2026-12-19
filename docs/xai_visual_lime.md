# Local visual attribution for the scene-aware IAQA model

Issue #88 implements regression LIME for the existing specialist IAQA model.
The target is the calibrated overall aesthetic prediction or one of eleven
native-scale aesthetic attributes, not the recommendation ranking score.
SHAP (ranking) and LIME (image prediction) have different explanation targets.

## Installation and model provenance

Install the optional XAI extra in the existing local vision/IAQA environment:

```powershell
python -m pip install -e ".[xai]" --no-cache-dir
python -m pip check
```

The optional scikit-image dependency implements SLIC segmentation; the local
LIME weighted regression is implemented with NumPy. Neither the external
LIME package nor SHAP package is called. No additional model checkpoint,
database, service, network inference, or GPU is required.

The CLI audits the recorded recommendation response, verifies its source image
against the dataset manifest, requires the original checkpoint fingerprint, and
fixes the scene index to the recorded classifier label (not the query scene or
human annotation). On the first all-on mask, it verifies the calibrated overall
score and available recorded preference attribute predictions against live
inference (absolute tolerance 1e-4). The predictor's own preprocessing, TTA,
calibration, and native attribute scales are preserved. No resizing of the
model input outside this existing preprocessing is introduced.

## Reproduce a live explanation

```powershell
python -m scripts.explain_visual_lime `
    --manifest data/manifests/test_content_safe_872.json `
    --input outputs/evaluation/xai/personalized_response.json `
    --rank 1 `
    --segmentation slic `
    --regions 24 `
    --samples 128 `
    --seed 42 `
    --threads 4 `
    --output-dir outputs/evaluation/xai/lime_rank1_seed42
```

Use a new directory for every run. Source evidence, predictions, and model
weights are never modified. The source must have a stored scene and IAQA score.
The image perturbation implementation accepts RGB images up to four million
pixels; it rejects larger inputs instead of changing the original model input.

## Method

1. Build SLIC regions on a preview with longest edge <=336 px (compactness 10,
   connected regions, Lab colors). The actual number of regions may differ from
   the requested number. Map labels onto the original EXIF-oriented image with
   nearest-neighbor interpolation. A deterministic rectangular grid is available
   only through explicit `--segmentation grid`, and is not SLIC.
2. Generate unique binary presence masks from a seeded Bernoulli(0.5) sampler,
   including the original and fully masked images in the training partition.
   Reserve at least sixteen masks (25% for the default 128 samples) for
   held-out fidelity measurement. No duplicate masks cross the split.
3. Replace disabled regions by their own original mean RGB color by default,
   or neutral gray with `--baseline gray`. Enabled pixels are unchanged.
   Process perturbations one at a time through the same IAQA predictor.
4. Calculate cosine distance d to the all-on mask and local weight
   `exp(-0.5 * (d / kernel_width)^2)`, default width 0.25.
5. Fit weighted ridge models to the binary masks, using all regions, with an
   unpenalized intercept and alpha 0.1. The multiple linear models share the
   same real inference matrix, so explaining twelve outputs does not require
   twelve times as many model calls.
6. Report original prediction error, weighted training and held-out MAE/R²,
   including undefined R² for essentially constant outputs. Negative held-out
   R² remains negative. Operational completion is not an accuracy claim.

At least twice the actual region count plus two masks are needed in the
training partition. If SLIC returns too few regions to generate unique masks,
increase requested regions or explicitly choose a lower sample count within
the bounds. If the actual region count is too high for the training budget,
increase samples (maximum 512). No silent fallback occurs.

## Artifacts

- `report.json`: source hashes, checkpoint, scene, seed, segmentation settings,
  original prediction parity, coefficient matrix (region × target), intercepts,
  fidelity metrics, run timing, and hashes of output files.
- `evidence.npz`: region label array, masks, real predictions, weights, fitted
  coefficients and intercepts. Row ordering and training boundary are in JSON.
- `original.png`, `regions.png`, `overview.png`: original, golden segment
  boundaries, and overview of visual evidence.
- `lime_overall_score.png`, `lime_ColorHarmony.png`, `lime_Symmetry.png`:
  default selected maps. Use `--maps` to choose other outputs.

Each map colors positive presence coefficients green and negative coefficients
red, with intensity normalized to the largest absolute coefficient for that
output. Zero has no tint. Colors are not probabilities, causal effects, or
absolute importance across maps. Coefficients have the native units of the
corresponding regression output; present-vs-replaced effects are local
surrogate approximations. The baseline, mask sampler, ridge fit, segmentation,
and held-out mask neighborhood affect fidelity. Region-mean replacement can
preserve color information while erasing texture; a gray baseline changes both.
Low fidelity, out-of-distribution perturbations, non-additive interactions,
and instability can limit valid interpretation. Independent multi-image,
multi-seed, deletion/insertion and computational evaluation are follow-up work.

SLIC API: https://scikit-image.org/docs/stable/api/skimage.segmentation.html#skimage.segmentation.slic
## Initial CPU Validation

The visual LIME pipeline was validated using a real AADB
landscape image and the pretrained scene-aware IAQA model.

| Parameter | Value |
|---|---|
| Device | CPU |
| Threads | 4 |
| Segmentation | SLIC |
| Perturbations | 128 |
| Random seed | 42 |
| Explanation time | 46.31 s |

| Prediction target | Held-out weighted R2 | Held-out weighted MAE |
|---|---:|---:|
| Overall aesthetic score | 0.8210 | 0.04035 |
| ColorHarmony | 0.8047 | 0.03929 |
| Symmetry | 0.7268 | 0.00074 |

The original model predictions exactly matched the recorded
IAQA scores for all three checked outputs.

These results represent an initial single-image validation.
Multi-image fidelity, stability, and computational evaluation
are addressed separately in the XAI evaluation stage.