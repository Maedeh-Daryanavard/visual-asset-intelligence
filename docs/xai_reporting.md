# XAI reporting and publication

Complete the numerical ranking evaluation and the ten-scene visual evaluation
described in [the protocol](xai_evaluation.md). Keep the original ranking response
JSONs beside the ranking evaluation JSON. Keep the visual report and compressed
per-image NPZ evidence in their original directory. Do not edit the evidence to
make the quality metrics pass.

## Offline verification and reporting

With the existing evaluation and XAI dependencies installed, run:

```powershell
python -m scripts.report_xai_evaluation `
    --ranking-report outputs/evaluation/xai/ranking_xai_evaluation.json `
    --visual-report outputs/evaluation/xai/visual_full/report.json `
    --pilot-report outputs/evaluation/xai/visual_pilot/report.json `
    --output-dir outputs/evaluation/xai/final_report
```

The optional pilot must be the same deterministic three-scene subset of the full
experiment with the same model provenance and config. Do not combine independent
or incompatible runs. Use a new output directory. No model inference, SQL or
vector search is performed by this command.

The command checks source hashes, reruns the pure ranking evaluation, verifies
scene coverage and model-call accounting, checks compressed evidence digests,
recreates the seeded masks and kernel weights, replays weighted train and held-out
metrics from the captured predictions and coefficients, recomputes signed stability,
checks curve endpoints and region orders, recomputes trapezoidal AUC and compares
image-aggregated metrics to the original report. The generated plots use
the actual verified JSON values for all twelve targets, including Content.
Use the same NumPy environment for exact seeded mask/order replay.

These are evidence consistency checks rather than independent real-model validation.
In particular, intermediate curve model scores are taken from the recorded
measurements, not inferred afresh. Digest checks guard against accidental changes
relative to the captured report, rather than authenticate arbitrary untrusted
experiments.

## Outputs

- `report.md`: readable aggregate methods, results and limitations.
- `summary.json`: aggregate evidence summary, selected runtime/config, source hashes,
  ranking reference sensitivity and scene-level means.
- `target_metrics.csv`: all-target means, ranges and defined counts.
- `scene_metrics.csv`: per-reference-scene metrics (one image per scene).
- `fidelity.png`, `stability.png`, `scene_fidelity.png`,
  `perturbation_advantage.png`: aggregate figures.

The figures retain negative R² and signed values when present and never replace
undefined metrics with zeros. Native score units and target-specific perturbation
axes are intentional. The smaller pilot is not independent validation.

Keep raw reports, compressed evidence, original ranking responses, model weights
and source images under ignored local paths. For the public documentation, publish
only the aggregate Markdown and its four aggregate PNG figures as a reviewed
snapshot inside `docs/evaluation/xai/`. The public snapshot does not contain
individual asset or query identifiers. The full machine-readable aggregate and
CSV files remain local unless deliberately reviewed for publication.

## CI

Include the following tests in the evaluation dependency job (the core test job
may skip optional NumPy/Matplotlib):

- `tests/test_xai_counterfactual.py`
- `tests/test_xai_evaluation.py`
- `tests/test_xai_visual_evaluation.py`
- `tests/test_xai_reporting.py`

There are no checkpoint, database or data downloads in these tests.
