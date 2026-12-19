# Reference-relative SHAP for recommendation scores

Issue #87 extends the exact ranking attribution architecture with empirical
interventional Shapley values. It explains a **recorded recommendation score**,
not the internals of the aesthetic model. No database access, model inference,
additional dependency, or change to ranking is required.

## Method and reference contract

Choose one returned target rank and 1–20 distinct other returned ranks from the
same recommendation response. The reference distribution places equal weight on
each selected asset. Selection is explicit: the returned assets are a conditional
top-k sample, not a representative sample of the full catalog.

Before explanation the original ranking audit validates the recorded scores,
contributions, missing-prediction decisions and preference profile. Target and
references must share criterion availability, effective weights, active preference
targets/importance and attribute coverage/effective weights. Incompatible
references are rejected, rather than imputed or silently reweighted.

For a fixed realized score function f and reference rows z, define

```text
v(S) = mean_z f(x_S, z_not_S)
phi_i = sum_{S not containing i} [
    |S|! (n-|S|-1)! / n! * (v(S union {i}) - v(S))
]
f(x) = v(empty) + sum_i phi_i
```

All coalitions of the active features are enumerated exactly (at most four
ranking criteria, or eleven preference attributes). This computes the
interventional SHAP estimand directly; the external Python `shap` package is
not required or called. Inactive/missing features with zero realized weight
receive zero attribution; missing data are not interpreted as zero feature values.

For the additive ranking function the result independently agrees with the
difference between the target contribution and the reference mean contribution.
Preference is decomposed further using the normalized attribute scores and
the actual similarity function `1 - abs(attribute_score - target)`, with the
realized attribute weights. This evaluates similarity for each reference row,
not similarity of the mean attribute score. The sum of nested attribute SHAP
values equals the ranking-level preference SHAP value; never add both levels
to the final score.

The report stores the exact response SHA-256, reference asset IDs and ranks,
model/policy provenance, baseline, score delta, signed attributions, independent
closed-form check values, coalition counts and numerical residuals. Completeness
is enforced at absolute tolerance 1e-8.

## Reproduce from recorded responses

From the repository root:

```powershell
python -m scripts.explain_ranking_shap `
    --input outputs/evaluation/xai/personalized_response.json `
    --output outputs/evaluation/xai/personalized_shap.json `
    --target-rank 1 `
    --reference-ranks 2 3 4 5
```

Repeat for the standard response. If the selected references violate the
comparability contract, choose compatible ranks from the same response and
document the change. Never mix responses from different queries or profiles.
A second reference choice can be used as a sensitivity probe, but values from
different baselines should not be compared as if they shared that baseline.

## Interpretation and limitations

Positive SHAP values indicate a higher score than the reference baseline through
that criterion; negative values indicate a lower score. They are expressed in
recommendation-score units, not probabilities or percentages. Feature correlations
are not modeled in this interventional game. Hybrid feature rows need not be real
images. The explanation is conditional on the recorded candidate set, realized
weights, missingness and preference targets. It is not causal evidence, global
feature importance, an explanation of the neural network, or a counterfactual
rank change. A score tie may still be resolved by the existing rank tie-break.
Numerical completeness does not establish human-perceived explanation quality.

Tests cover exact coalition enumeration with interactions, nonlinear similarity,
dummy effects, bounds, known production ranking scores, reference order and
baseline, nested completeness, missingness checks, input integrity and provenance.
Image-level LIME and independent fidelity/stability evaluation are separate work.
## Initial Reference-Based Validation

Exact empirical SHAP was validated using recorded standard
and personalized recommendation responses.

| Metric | Standard | Personalized |
|---|---:|---:|
| Reference baseline | 0.890907 | 0.819758 |
| Target score | 0.953263 | 0.881846 |
| Sum of SHAP values | 0.062356 | 0.062088 |
| Completeness residual | 0.0 | 0.0 |

The nested preference attribution also satisfied numerical
completeness within floating-point tolerance.