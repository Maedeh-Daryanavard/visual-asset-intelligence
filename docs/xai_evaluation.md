# Comprehensive XAI evaluation protocol

This protocol separates numerical correctness, local surrogate quality, explanation
stability, perturbation-based score effects, and computational cost. It does not
treat operational success as evidence of high explanation quality.

## Recorded ranking evidence

Use the original standard and personalized recommendation responses, not the
derived explanation reports. The evaluator audits every returned recommendation,
reconstructs the original ordering, and reports the maximum absolute score residual.
For every target, exact empirical Shapley values are checked against the additive
score and the preference decomposition. References must share the same realized
criterion weights, availability and preference coverage. Targets without comparable
references are explicitly counted, not given artificial explanations.

Reversing the same reference list checks order invariance. Removing one reference
at a time changes the empirical baseline; changes in SHAP values under this
experiment quantify **reference sensitivity**, not stochastic instability.
Counterfactual rank-one goals are evaluated for available aesthetic and captured
positive-importance preference features. The returned solution, endpoint and the
preceding grid step are replayed under the original policy. A found solution must
satisfy its goal; unreachable and already-satisfied goals are valid outcomes.
Grid-boundary checking relies on the monotonic one-feature intervention used by
the ranking algorithm; it is not a general counterfactual optimizer.

All results are conditional on the returned candidate set (e.g. 5 of 20), not the
entire catalog. The two response captures may share images and are not independent
samples of user behavior. Timing is wall-clock computation for each explanation or
search, excluding the original retrieval call.

## Visual LIME

Select one image from each populated reference scene in the verified test manifest,
using a fixed hash-based selection seed. A smaller pilot is a deterministic subset
of the ten-scene run. Selection is based on the manifest reference labels, not
model predictions or explanation quality. Explicitly null reference scene labels
are excluded from the stratified sampling population, with the total number of
manifest images, labeled images, missing labels and counts per scene reported.
Unknown non-null labels are rejected rather than silently discarded. All selected
assets have a valid reference scene, although these labels can originate from
annotation matching or classification. This benchmark does not represent the
unlabeled part of the manifest. The scene classifier is run once on each original
image. The predicted scene is frozen for all perturbations; this
explains the scene-conditioned IAQA regressor, not the scene classification stage.
The evaluation does not compare the fresh outputs to stored database predictions;
that parity was validated separately in the single-image LIME pilot.

Use the same SLIC regions, region-mean replacement baseline, kernel width 0.25,
ridge alpha 0.1, 128 unique masks and seeds 42 and 43 per image. The region count
may vary across images: SLIC requests are tried in the predeclared order
24, 32, 40, 56, 64, 16, 8 until mask sampling is feasible. All attempts are reported.
No substitution of another image or segmentation algorithm is performed on failure.
Within each seed, 25% of masks (at least 16) are withheld from fitting. Repeated
pixel-identical perturbations are cached within an image, not across images.

For all twelve native regression outputs, report:

- Held-out local weighted R², weighted MAE and original-image surrogate error.
- Signed Spearman correlation with average ties, top-five absolute-coefficient
  Jaccard overlap and sign agreement across aligned regions. Zero coefficients
  are omitted from the top-k sets; undefined metrics remain null.
- Image-level means across seeds and seed pairs, then equal-weight image summaries
  (mean, min, max and defined count). Negative R² is valid and must be retained.

For overall_score, ColorHarmony and Symmetry also evaluate deletion and insertion:
remove/restore regions in descending **signed** coefficient order, measuring
the actual model score over four intervals, with two reproducible random-order
controls per image. Fractions refer to number of regions, not pixel area. AUC is
trapezoidal in the model's native score units. Report
random deletion AUC minus ranked deletion AUC, and ranked insertion AUC minus
random insertion AUC. Larger positive advantages indicate the expected direction
under this replacement operation. Negative values are valid findings. The
replacement baseline and potentially out-of-distribution perturbations constrain
interpretation; the curves do not prove causal pixel importance or human agreement.
All curve points and random permutations are saved.

The model and scene checkpoint identity, corpus manifest hash, timing, actual model
calls, cache hits, sampled process RSS and compressed fit evidence are recorded.
RSS is sampled around inference and loading, not an instrumented exact peak.
LIME quality metrics do not have a predeclared universal pass threshold.
An incomplete or failed run is not silently removed from the denominator.
A ten-image experiment is a small stratified engineering benchmark, not a
population-level reliability estimate.

## Execution

Run the ranking evaluator before model evaluation. Use a new visual output
directory per run. A plan-only run verifies the manifest and prints selected
assets without loading models or writing artifacts. Use the same configuration
for the pilot and ten-scene run. Keep artifacts under ignored outputs/evaluation/xai.
The experiment does not write to PostgreSQL or Qdrant. Do not commit generated
images, reports, model weights, or datasets. After completing both evaluations,
publish measured results, limitations, and reproducibility details separately.
