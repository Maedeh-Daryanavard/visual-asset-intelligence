# Counterfactual and what-if ranking analysis

Issue #89 adds read-only ranking simulation to the explainability layer.
SHAP explains the reference-relative recorded score; visual LIME explains
the specialist model's local image prediction; this tool evaluates hypothetical
changes to ranking inputs. It does not retrain the model, edit an image,
execute retrieval, write to the database, or change a stored preference profile.

## Scope and baseline

The recorded recommendation response is audited first. The tool replays
the original scores, effective weight normalization, missing-evidence policy,
preference matching and deterministic ordering with the production ranking
primitives. Replay must match recorded scores within 1e-8 and exactly match
recorded ranks. Retrieval component scores are fixed at recorded values
(the underlying retrieval RRF configuration need not be reconstructed).

Only previously returned candidates can be evaluated. If a response contains
five results from twenty original candidates, the simulation ranks those five,
not the remaining fifteen or the full catalog. Previously excluded or truncated
candidates cannot re-enter because their evidence is not present. Reports record
the original, simulated, and unobserved candidate counts. No inferred full-catalog
rank is claimed.

## What-if scenarios

A scenario JSON may include:

- `weights`: all four explicit requested weights (retrieval, aesthetic, context,
  preference), each in [0,1], with a nonzero active sum. Actual effective weights
  are calculated according to production missing-prediction rules.
- `target_scene`: a supported scene label, or JSON null to disable context.
  Omitting this key retains the original target scene. A change to this target
  does not alter classifier labels or re-run the IAQA network.
- `context_matching_mode`: exact or confidence_weighted.
- `preference_targets`, `preference_importance`: maps for attributes already
  captured in the original active profile. Values are normalized [0,1].
  A positive preference weight requires captured preference evidence.
- `hypotheses`: list of originally returned ranks with a temporary normalized
  aesthetic score or normalized attribute scores, for example:

```json
{
  "hypotheses": [
    {
      "rank": 2,
      "aesthetic": 0.95,
      "attributes": {"ColorHarmony": 0.9}
    }
  ]
}
```

Attribute values are converted into the existing native ranges before production
preference matching. Missing or uncaptured predictions cannot be invented.
Exclusions resulting from hypothetical policy/weight changes are reported with
null rank/score rather than misleading zeros. The original missing-prediction
and missing-preference policies remain fixed.

## Single-feature counterfactual goal

Given an original returned rank and desired maximum rank, search for the smallest
sufficient change on a normalized grid with step 0.001, measured from the recorded
feature value. For aesthetics the search moves toward 1; for an already active,
available preference attribute it moves toward the recorded preference target
(which can be lower or higher). The exact endpoint is included even if it is
between grid points. All other candidates, features, weights, policies and scene
inputs remain fixed. Scores and deterministic tie-breaks are recomputed using
the same ranking functions.

Because active weights and availability are fixed and these one-dimensional
directions monotonically improve or preserve the score, binary search locates
the first successful grid point. A separate preceding grid point check verifies
minimality within this grid. The goal can be:

- `found`: a sufficient hypothetical change exists and its previous grid point
  fails the requested rank.
- `already_satisfied`: the recorded rank is already at least as good as requested.
- `unreachable`: even the maximum change in that direction is insufficient.

This is not a continuous global optimum, a causal claim, or a feasible physical
image edit. An unreachable result is conditional on the specified single feature,
direction, bounds, original ranking settings and recorded candidate set.

## Reproduce

```powershell
python -m scripts.explain_counterfactual `
    --input outputs/evaluation/xai/personalized_response.json `
    --scenario configs/xai_weights.example.json `
    --asset-rank 2 `
    --desired-rank 1 `
    --feature aesthetic `
    --output outputs/evaluation/xai/what_if_weights.json
```

Use the provided preference scenario separately:

```powershell
python -m scripts.explain_counterfactual `
    --input outputs/evaluation/xai/personalized_response.json `
    --scenario configs/xai_preferences.example.json `
    --asset-rank 2 `
    --desired-rank 1 `
    --feature ColorHarmony `
    --output outputs/evaluation/xai/what_if_preferences.json
```

The example preference scenario assumes ColorHarmony and Symmetry are present
in the recorded active profile. The optional goal is always solved against the
**original** ranking settings, not the simultaneous what-if scenario. Omit
`--scenario` for a no-change replay and use no goal flags for a scenario-only
report. Reports contain source/scenario SHA256, scope and provenance, score and
rank changes, component scores, effective weights, contributions, exclusions,
and goal feasibility/boundary evidence. Output does not overwrite input files.

Tests cover exact baseline parity, production ranking agreement, missing data,
new exclusions, context activation, attribute interventions, no mutation,
unobserved candidates, tie-breaks, found/unreachable/already satisfied goals and
artifact provenance. The [XAI API](xai_api.md) and [interactive dashboard](xai_dashboard.md)
expose these same conditional operations without changing the catalog.
## Initial Validation on Recorded AADB Recommendations

Counterfactual analysis was validated using standard and
personalized recommendation responses containing five
returned assets from an original pool of twenty candidates.

| Scenario | Initial rank | Goal rank | Required normalized change | Outcome |
|---|---:|---:|---:|---|
| Standard aesthetic | 2 | 1 | +0.157 | Found |
| Personalized aesthetic | 2 | 1 | +0.264 | Found |
| Personalized ColorHarmony | 2 | 1 | Not feasible | Unreachable |

The original recommendation scores were reproduced with
a maximum numerical residual of 0.0.

Increasing the requested aesthetic weight from 0.20 to 0.55,
while adjusting the other ranking weights, promoted the
original fourth-ranked asset to the second position.

The counterfactual boundary was verified using the
preceding grid point with a resolution of 0.001.

These results are conditional on the recorded returned
candidate set and the specified hypothetical interventions.