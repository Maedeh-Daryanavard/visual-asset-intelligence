# v0.4.0 — XAI release validation

Issue #92 closes Phase 4 (Explainable AI and Counterfactual Analysis).
This procedure is a release gate, not a claim that every check has already
run. The [evaluation report](evaluation/xai/report.md) and
[XAI API guide](xai_api.md) describe previously captured actual-model
experiments. Neither the trained model weights nor the ranking function
need to change for this release. No new database migration is required
by the Phase 4 changes.

## 1. Freeze and validate the source version

Start from an up-to-date main, create a release branch, and stop API and
dashboard processes before offline work. Apply the version and
documentation changes. Update editable installation metadata and run
the full regression suite in the project virtual environment:

```powershell
python -m pip install -e . --no-deps --no-build-isolation
python -m pip check
python -c "from importlib.metadata import version; assert version('visual-asset-intelligence') == '0.4.0'; print(version('visual-asset-intelligence'))"
python -m ruff check .
python -m ruff format --check .
python -m compileall -q src frontend scripts
python -m pytest -q
git diff --check
```

Remove temporary database, vector-store and feature-flag overrides before
running default tests. Do not select the evaluation database for destructive
integration tests. Use the existing isolated test database if separately
running PostgreSQL integration tests. Every test failure must be resolved
before publishing. Report skips and warnings instead of silently counting
them as passing tests.

## 2. Verify previously captured XAI experiments

Re-audit the original standard and personalized recommendation responses
and the existing ten-scene visual evidence using the reporting command:

```powershell
python -m scripts.report_xai_evaluation `
    --ranking-report outputs/evaluation/xai/ranking_xai_evaluation.json `
    --visual-report outputs/evaluation/xai/visual_full/report.json `
    --pilot-report outputs/evaluation/xai/visual_pilot/report.json `
    --output-dir outputs/evaluation/xai/release_v040_report
```

Use a new empty/nonexistent destination. Preserve the source JSONs and
per-image NPZ evidence. This verifies stored model output and numerical
consistency, not independent inference. See [reporting](xai_reporting.md).
The recorded results are valid only under the original data, models and
evaluation configuration; no broad accuracy threshold is implied.

## 3. Rebuild the release document index

Changes to indexed Markdown invalidate the previous corpus. Once README
and other allow-listed documents are final, follow
[corpus preparation](rag_corpus.md) using
`outputs/evaluation/rag_v040`. Retain the same twelve-source allowlist and
authored benchmark (twelve answerable questions and two unknown controls).
Preserve the frozen original and v0.3.0 release corpora. Build the new index
offline from the existing pinned MiniLM snapshot; verify-only must pass,
a second index build must reuse the cache and insert zero points, and
retrieval metrics must be recorded independently of the earlier revisions.
If any indexed source changes afterward, regenerate the current release
artifacts and repeat these checks.

## 4. Local integrated smoke checks

Use the evaluation database, its existing image-vector storage, the
pinned local model cache and a single worker bound to 127.0.0.1.
Check the root API's version is 0.4.0 and verify the configured database
before requests. Keep the two runtime profiles separate to bound memory:

- **XAI profile:** assistant and RAG off, visual XAI and IAQA enabled,
  CPU with four threads. Run the existing
  `scripts.check_ranking_xai_api` on both recorded response captures,
  followed by `scripts.check_visual_xai_api` for rank 1 of the personalized
  capture (128 samples, 24 requested regions, seed 42). Write new reports
  and verify all parity, rejection and no-write checks. A single-image
  probe is sufficient for integration; do not rerun the ten-scene benchmark
  simply to release. Confirm the dashboard's ranking contribution views,
  SHAP, what-if, counterfactual and explicit LIME execution; check navigation
  from recommendations and stored predictions.
- **Assistant/RAG profile:** stop the first server before starting this one.
  Visual XAI and online IAQA off, assistant rules-only routing, document
  source search enabled, experimental QA off, and the new artifact
  directory configured. Run `scripts.check_assistant_api`,
  `scripts.check_catalog_assistant_api` and `scripts.check_rag_api`
  with the existing evaluation references and new report destinations.
  Confirm the ranking XAI endpoints remain available without visual
  inference, and the assistant/document dashboard shows verified evidence
  rather than silently promoting search results to answers.

See [XAI dashboard](xai_dashboard.md) and
[assistant dashboard](assistant_dashboard.md) for setup. Do not run
standalone indexing or open the same local Qdrant storage concurrently.
Do not expose these unauthenticated services on a public interface.

## 5. Publish

Keep raw data, source images, weights, vector storage, local logs and
model evidence under ignored local paths. The published aggregate
documentation contains no private asset identifiers. Review the diff,
record final regression and smoke outcomes in the pull request, and
include `Closes #92` only after local validation. All required CI checks
must pass before merging.

After merging, switch to main, pull with `--ff-only`, fetch tags and check
the working tree, installed package version, and merged commit. Create
the annotated tag `v0.4.0` on the verified main commit only if the tag does
not already exist. Push it and publish the matching GitHub Release from
the changelog. Confirm Issue #92 and the Phase 4 milestone are closed.
Do not force-update or reuse a published release tag.

## Interpretation and boundaries

Exact arithmetic and validated input contracts establish consistency
with the recorded ranking and model outputs, not source authenticity.
Reference-relative SHAP depends on the specified empirical reference,
and conditional counterfactuals cannot promise full-catalog rank changes
or feasible physical image edits. LIME is a local surrogate for a
specific checkpoint, fixed scene and perturbation distribution. The
ten-scene benchmark is small; its quality statistics and sampled memory
must not be generalized to all images, human judgments or production
throughput.

Phase 5 (model lifecycle, monitoring and efficient hybrid ANN–SNN serving)
and Phase 6 (production deployment and Azure integration) remain future
work.
## Final v0.4.0 validation results

Validation was performed on the local CPU evaluation environment on 20 December 2026.

### Regression and evidence verification

- 1,702 tests passed, 73 skipped, 386 subtests passed, and no test failures.
- Dependency checks, Ruff linting, formatting, compilation and Git whitespace checks passed.
- Package metadata and the live FastAPI version were verified as 0.4.0.
- Previously captured ranking and visual XAI evidence was replayed successfully without additional model inference.
- Ranking reconstruction, SHAP completeness, counterfactual replay, visual fidelity, stability and perturbation calculations were verified.

### Integrated XAI validation

All four ranking explanation operations passed on both the standard and personalized recommendation responses. Invalid and manipulated evidence was rejected.

The repeated visual LIME HTTP probe used 128 shared model calls and completed in 52.72 seconds on CPU. Original prediction parity was verified for all twelve outputs, with unchanged asset and prediction counts.

| Target | Held-out weighted R² | Weighted MAE |
|---|---:|---:|
| Overall aesthetic score | 0.8210 | 0.040349 |
| ColorHarmony | 0.8047 | 0.039287 |
| Symmetry | 0.7268 | 0.000742 |

Interactive XAI operations and cross-page dashboard navigation were validated manually. Ranking explanations remained available when visual inference was disabled.

### Release document retrieval

The v0.4.0 document corpus contains 12 documents, 175 chunks, 12 answerable questions and two unanswerable controls.

The initial index build inserted 175 vectors of dimension 384. The second build reused the embedding cache and inserted zero additional points. No token overflows were truncated.

| Method | Hit@5 | Recall@5 | MRR@5 | NDCG@5 |
|---|---:|---:|---:|---:|
| BM25 | 0.5833 | 0.5000 | 0.4028 | 0.4087 |
| Dense | 0.6667 | 0.5833 | 0.4444 | 0.4375 |
| Hybrid RRF | 0.9167 | 0.8333 | 0.4778 | 0.5277 |

These measurements concern the refreshed release corpus, not an unchanged benchmark corpus. They do not establish an isolated improvement in retrieval algorithms or general question-answering accuracy.

### Backward compatibility

The multimodal assistant, confirmation-based catalog queries, controlled SQL reasoning and document RAG API passed integrated validation. Experimental document QA remained disabled. Document source integrity, confirmation and replay protection, and read-only database behavior were verified.

The local release validation requirements have been satisfied. Publication remains subject to successful GitHub CI and release tagging.