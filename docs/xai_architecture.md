# Explainable AI architecture (Phase 4)

## Design and scope

Phase 4 extends the stable v0.3.0 recommendation system without altering its
trained IAQA weights or ranking function. Explanation targets are deliberately
separate:

| Target | Evidence or method | Scope |
| --- | --- | --- |
| Realized recommendation score | Exact additive decomposition (implemented) | Returned candidates and realized effective weights |
| Personalization | Exact decomposition of preference similarity (implemented) | Active preferences and recorded available attributes |
| Pairwise ranking | Signed contribution differences (implemented) | Two returned candidates from the same response |
| Reference-relative ranking attribution | SHAP/Shapley comparison (implemented) | Explicit baseline/reference and fixed availability policy |
| Specialist IAQA predictions | Image/superpixel perturbations, LIME and visual attribution (implemented) | Pinned checkpoint, preprocessing, target and scene input |
| What-if analysis | Controlled reranking and normalized feature substitutions (implemented) | Explicit intervention on fixed candidate pool or a single model input |

A prediction explanation is not causal evidence about human aesthetics.
Neither a predicted attribute nor a generated visual caption is a human
judgment. A ranking explanation describes the ranking function, not how the
vision model produced its predictions.

## Architecture

```mermaid
flowchart TD
    A["Existing retrieval + IAQA predictions + preferences"] --> B["Existing recommendation engine"]
    B --> C["RecommendationResponse JSON (unchanged)"]
    C --> D["Schema + numerical and policy audit"]
    D --> E["Exact score + attribute decomposition"]
    E --> F["Pairwise comparison + versioned JSON evidence"]
    F --> G["CLI (implemented)"]
    F --> H["Bounded read-only XAI API"]
    C --> I["Reference-relative SHAP / What-if"]
    I --> H
    J["Pinned IAQA checkpoint + registered image + stored scene"] --> K["Opt-in fixed-scene visual LIME"]
    K --> H
    H --> L["Interactive XAI dashboard"]
    C -. Selected rank and recorded evidence .-> L
    J -. Selected asset and model version .-> L
```

The numerical ranking XAI modules have no database, vector-store, model,
plotting or web dependency beyond the existing Pydantic response schemas
and pure ranking functions. They receive a recorded result, never rerank
the full library, and do not persist explanations in PostgreSQL.
The API and dashboard reuse these modules. The separate optional visual
runtime reads a registered image and stored prediction, checks the pinned
checkpoint and original score parity, and shares the IAQA inference lock.
The original recommendation engine and model weights are unchanged.
See the [XAI API](xai_api.md) and [dashboard](xai_dashboard.md).

Outputs use method `exact_additive_ranking_v1`, schema version 1 and
absolute numerical tolerance 1e-8. CLI reports record SHA-256 of the exact
source response bytes and the recorded aesthetic model name/version,
target scene, matching mode and missing-data policies. They include
asset IDs, ranks, availability, requested/effective weights and the
numeric evidence. They are local artifacts, not signed records or proof
of the authenticity of caller-supplied data.

## Exact decomposition

For a candidate with normalized criterion values \(s_j\) and realized
effective weights \(w_j\), the engine computes

\[
R = \sum_{j\in\{r,a,c,p\}} w_j s_j.
\]

The new audit checks effective weights against the production missing-data
policy, recomputes context and aesthetic normalization from recorded inputs,
and checks every weighted contribution and final score. Missing scores stay
null and can contribute zero only if their effective weight is zero. Disabled
criteria are distinct from unavailable criteria. The score residual is
reported rather than silently corrected.

If personalization is active, each covered attribute has normalized
prediction \(a_i\), target \(t_i\), and positive importance \(p_i\).
The similarity and ranking contribution are

\[
m_i=1-|a_i-t_i|,
\qquad
C_i=w_p \frac{p_i}{\sum_{k\in A}p_k}m_i,
\]

where \(A\) contains the attributes included by the actual matching policy.
With strict matching a missing active attribute makes the preference score
unavailable; with available-only matching the denominator includes only
available attributes. Effective attribute weights and contributions are zero
if personalization is unavailable or has zero effective ranking weight.

The audit rebuilds the active preference targets and raw available predictions
from the response, calls the existing preference matching function, and
compares coverage, per-attribute similarity, contributions, and summed
preference contribution. Zero-importance profile entries are not recorded by
the engine and are not reconstructed.

For example, with realized preference weight 0.20, target ColorHarmony 1.0,
normalized prediction 0.75, and no other active preference, the ranking
contribution is 0.15. This is a contribution to the recommendation score,
not a claim that ColorHarmony caused the specialist aesthetic score.

## Pairwise ranking

For two returned images A and B, report the signed score difference

\[
R_A-R_B=\sum_j(C_{j,A}-C_{j,B}).
\]

The preference difference is also decomposed by attribute. Criterion
deltas may be negative; the sum matches the final-score difference. If
effective weights differ (e.g. missing-data redistribution), the report
flags this explicitly and includes weight differences. Identical recorded
scores are distinguished from tie-breaking by retrieval rank; the engine's
secondary asset-ID rule is preserved. No term is a counterfactual effect.

Only returned candidates are auditable. Non-returned or excluded candidates
cannot be reconstructed from a top-k response, and RRF normalization cannot
be independently reconstructed without the original retrieval configuration
and ranks. The normalized retrieval component is therefore treated as
recorded evidence. The audit checks internal consistency, not source truth,
global optimality, rank recall or model accuracy.

## CPU-local workflow

Run from the repository root in the existing virtual environment.
The input is the full JSON response of the existing
`POST /recommendation/recommend` endpoint or the `scripts.recommend_images`
CLI. Do not use partial tool evidence or old benchmark tables as input.

```powershell
python -m pytest tests/test_xai_attribution.py -q
python -m scripts.explain_recommendation `
    --input outputs/evaluation/xai/personalized_response.json `
    --output outputs/evaluation/xai/personalized_attribution.json `
    --compare-ranks 1 2
```

Both commands are independent of PostgreSQL, Qdrant and any checkpoint.
By default the CLI compares rank 1 and 2, if both exist. For a single result
or empty response it provides no pairwise comparison. Explicit comparison
ranks must be distinct returned ranks. An invalid or inconsistent response
fails rather than producing a corrected or guessed explanation. The CLI
accepts complete JSON up to 4 MiB, rejects duplicate keys, and will not
overwrite the input. Preserve reports under the ignored `outputs/` tree.

## Evaluation and resource policy

The foundation tests run real ranking functions on synthetic candidates and
check conservation of scores, signed pairwise differences, partial and
missing data, policy behavior, ties, invalid evidence, and no mutation.
Real-image results should be audited separately on the evaluation database
using the existing API. These audits do not test causal explanation quality.

The implemented SHAP method fixes the empirical reference distribution, and
visual explanations record the checkpoint, source identity and fixed scene.
Bounded CPU pilots and deterministic seeds support separate evaluation of
fidelity, sensitivity, stability and latency. Explanation methods should never present
a heatmap as ground truth. Counterfactual outputs must identify changed
inputs and what was held constant. Optional XAI and model inference dependencies remain unnecessary for
default ranking explanation startup; visual inference is opt-in. The
[offline evaluation report](evaluation/xai/report.md) documents the measured
limits of these methods.

This document is intentionally outside the v0.3.0 RAG source allowlist.
Adding it does not regenerate the frozen or release RAG corpora.
## Initial implementation validation

The exact ranking attribution foundation was validated using CPU-only automated tests and real recommendation responses from the 872-image evaluation catalog.

| Validation | Result |
| --- | --- |
| Automated tests | 110 passed |
| Subtests | 24 passed |
| Standard recommendation audit | 5/5 results passed |
| Personalized recommendation audit | 5/5 results passed |
| Personalized maximum score residual | 0.0 |
| Code quality and compilation | Passed |

For the evaluated landscape query, the standard ranking score difference between the first and second images was 0.039031. The personalized score difference was 0.052608, including a positive preference contribution difference of 0.020431.

The observed differences are exact decompositions of recorded ranking scores, subject to numerical precision. This is a local engineering validation on one query, not an independent evaluation of explanation quality or human aesthetic preferences.