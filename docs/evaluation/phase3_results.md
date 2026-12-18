# Phase 3 evaluation — VLM, LLM and RAG

Version scope: v0.3.0, local CPU engineering validation (issues #68–77).
These are measurements from the recorded development and fresh-question
experiments on the Windows evaluation workstation (Intel Core i7-1165G7,
approximately 16 GB RAM, no CUDA; model pilots used four CPU threads).
Different workloads have different denominators. A passing test is not a
claim of model accuracy, general security, or production performance.

## 1. Vision-language metadata

The paired comparison used ten CADB-matched validation images disjoint
by exact asset hash from the 872-image evaluation manifest, with unchanged
v2 prompts and CPU settings.

| Measurement | SmolVLM-256M | SmolVLM-500M |
| --- | ---: | ---: |
| Images completed | 10/10 | 10/10 |
| Exact scene reference matches | 1/10 | 6/10 |
| Accepted object-response formats | 0/10 | 8/10 |
| Mean warm caption latency | 2334.7 ms | 5290.3 ms |
| Captions reaching the 64-token budget | 0/10 | 3/10 |

The 500M validation run sampled a peak process RSS of 3166.6 MiB.
A separate ten-image persistence pilot with 500M had 3/10 exact scene
matches and 10/10 accepted object formats. These previously inspected
test images do not constitute a blind caption/object accuracy assessment.

The selected 500M workflow persisted ten observations, retained all ten
on identical re-import (zero new rows) and inserted five more through
incremental extraction. The cached pilot skipped model loading.
Coverage was 15/872 (1.72%), all unreviewed, with 857 assets remaining.
The five-new-record batch took 48.46 seconds inclusive of initialization
and persistence. The generated scene/object observations are not
ground truth or replacements for dedicated specialist predictions.
Version-specific storage, bounded provenance and read-only evidence
access were validated separately.

See [quality controls](../vlm_quality_controls.md),
[persistence](../visual_metadata_persistence.md),
[incremental extraction](../incremental_visual_metadata.md) and
[metadata API](../visual_metadata_api.md).

## 2. Local LLM and tool planning

Qwen/Qwen2.5-0.5B-Instruct was evaluated using the pinned CPU adapter.

| Check | Result |
| --- | ---: |
| Original strict JSON parsing | 0/4 |
| Original outputs in a single JSON fence, exact objects | 4/4 |
| Few-shot bare JSON, exact objects | 2/4 |
| Typed regression cases, schema accepted / exact | 4/4 / 4/4 |
| Typed new cases, schema accepted / exact | 4/4 / 3/4 |
| Raw Qwen routing proposals exact | 3/9 |
| Guarded expected plans with Qwen | 11/12 |
| Synthetic guarded plans | 12/12 |

Schema acceptance does not imply factual accuracy. One typed new intent
was incorrect and the free-text summary invented an unsupported total.
The synthetic routing cases are engineering controls, not additional
model predictions. Neither routing experiment executed tools.

All six original live tools (asset details, aesthetic predictions,
generated observations, visual similarity, semantic search, recommendation)
passed against the isolated evaluation catalog. HTTP validation checked
plan preview, explicit confirmation, cancellation, input validation and
one-time token consumption. The optional HTTP Qwen fallback did not
successfully infer in the recorded run: it safely clarified without tool
execution. Standalone Qwen inference was successful. The default rules-only
routing is deliberate and does not require the LLM for recognized requests.

See [LLM and agent validation](../llm_agent_validation.md)
and [assistant API](../assistant_api.md).

## 3. Controlled database reasoning

The seventh tool, catalog_query, executes only finite parameterized
SQLAlchemy SELECT recipes in PostgreSQL read-only transactions.

| Check | Result |
| --- | ---: |
| Direct reference query comparisons | 8/8 |
| Confirmed HTTP reference query comparisons (rules mode) | 8/8 |
| Real Qwen guarded catalog paraphrases exact and ready | 3/6 |
| Unresolved/wrong Qwen catalog proposals clarified | 3/6 |
| Synthetic guarded catalog paraphrases | 6/6 |
| Selected database and vector inventories after live smoke | Unchanged |

The query results refer to stored catalog records and specialist model
predictions, not ground-truth visual labels. The checks are not an
adversarial database security assessment or unrestricted text-to-SQL.

See [catalog query validation](../catalog_queries.md).

## 4. Document retrieval and answer quality

### Frozen experimental corpus

The measurements below precede the final release documentation refresh.
All used the same 12 allowed Markdown documents, 140 chunks, pinned
all-MiniLM-L6-v2 encoder (384-dimensional vectors) and existing hybrid
retrieval. The held-out questions were authored separately from the
development questions, but use the same documents; this is not evaluation
on unseen corpora or a human-annotated external benchmark.

Development retrieval results on the 12 answerable questions:

| Method | Hit@5 | Recall@5 | MRR@5 | NDCG@5 |
| --- | ---: | ---: | ---: | ---: |
| BM25 | 0.6667 | 0.5833 | 0.3292 | 0.3759 |
| Dense MiniLM | 0.6667 | 0.5833 | 0.4722 | 0.4573 |
| Hybrid RRF | 0.8333 | 0.7917 | 0.4500 | 0.5022 |

These metrics describe designated source-anchor recovery, not exhaustive
relevance or generated answer accuracy.

### Reader comparison

| Measurement | Qwen selection, development | RoBERTa split, development | RoBERTa full, development | RoBERTa full, fresh questions |
| --- | ---: | ---: | ---: | ---: |
| Answerable questions | 12 | 12 | 12 | 12 |
| Unanswerable controls | 2 | 2 | 2 | 6 |
| Reference found in top-10 sources | 12/12 | 12/12 | 12/12 | 10/12 |
| Answerable questions answered | 12/12 | 3/12 | 2/12 | 3/12 |
| Citation with authored anchor | 2/12 | 2/12 | 1/12 | 3/12 |
| Correct control abstention | 0/2 | 2/2 | 2/2 | 6/6 |
| Citation integrity | 14/14 | 14/14 | 14/14 | 18/18 |
| Operational failures | 0 | 0 | 0 | 0 |

In the fresh-question experiment the reference was recovered for 10/12
answerable questions at both top five and top ten (83.33%). The unchanged
full-chunk RoBERTa reader with margin 3.0 answered three answerable
questions (25%); all three selected spans lay within the authored anchors.
It abstained on nine answerable questions and all six controls.
The six controls concerned plausible but undocumented system characteristics.
All 18 source-result, search-only contract, citation and span-integrity
checks passed. Structural integrity includes correctly empty answer
citations/spans for abstention; it is not evidence that 18 answers were correct.
The 18-case aggregate is recorded from the reported successful local CLI
console summary, without an independent review of every per-case answer.

The fresh-question evaluation tested the offline full-chunk reader;
the optional HTTP experimental reader retains the earlier split-passage
implementation. The fresh-question numbers must not be attributed to
the HTTP reader. Likewise, successful search-only retrieval is not
generated factual answering.

**Release decision:** use source search as the default Document Intelligence
mode. Keep extractive QA opt-in and experimental; do not promote retrieved
excerpts into answers or enable Qwen-based evidence selection as a
production answer generator. The model's low answer coverage and small
number of controls warrant further evaluation, not threshold tuning on
these questions.

See [document retrieval](../rag_retrieval.md),
[reader comparison](../document_answers.md) and
[document API](../document_rag_api.md).

### Provenance and reproducibility

Frozen development source revision: repository commit 035b782
(before the Step 73 dashboard and documentation refresh).

- Corpus SHA-256: `5c0742db4e7059ea668bc0d267cb2d5ba0c784e7fea71c78100d744c286bc819`
- Development benchmark SHA-256: `973fada5b41127ca132aec78a817e78cac32c2c6212304cf6ffc27bb9004cc1d`
- Fresh-question benchmark SHA-256: `82a012e4cf98f2659f57badcc04fe2f335cda0d1fa937bb95f776a615fd64ec1`

The original report files are retained in the ignored
`outputs/evaluation/rag/` directory, including
`retrieval_evaluation.json`, `grounded_rag_evaluation.json`,
`reader_evaluation.json`, `full_chunk_reader_evaluation.json` and
`heldout_document_evaluation.json`. The latter is produced with
`scripts.evaluate_heldout_documents`. The fresh question specification
is versioned in [rag_release_questions.json](../rag_release_questions.json).

To repeat the fresh-question experiment against the original artifact
directory after the documentation has changed, archive the frozen sources
into a new ignored directory, then add only the fresh-question specification
from the release branch. Use the current evaluation implementation from the
repository root, with the original cached model revisions and a copy of the
original index. Stop the backend before copying local Qdrant artifacts.
If the original index is unavailable, rebuild it using the frozen original
source root and benchmark as described in the corpus/index guides.
Do not place benchmark questions or evaluation reports into the document
corpus.

```powershell
$root = "outputs/evaluation/rag_frozen_sources"
git archive --format=zip --output=outputs/evaluation/rag_frozen_sources.zip 035b782
Expand-Archive -LiteralPath outputs/evaluation/rag_frozen_sources.zip -DestinationPath $root
Copy-Item docs/rag_release_questions.json "$root/docs/rag_release_questions.json"
$env:HF_HUB_OFFLINE = "1"
$rerun = "outputs/evaluation/rag_frozen_rerun"
if (Test-Path $rerun) { throw "Choose a new rerun directory." }
Copy-Item -LiteralPath outputs/evaluation/rag -Destination $rerun -Recurse
python -m scripts.evaluate_heldout_documents --root $root --artifact-dir $rerun --threads 4 --batch-size 4
```

Check the corpus and benchmark hashes match the frozen results. The CLI
writes its usual report filename within the copied rerun artifact
directory, leaving the original experiments untouched.
Never overwrite the original corpus with release-document bytes.
For the current release documentation, prepare and index
`outputs/evaluation/rag_v030/` as described in
[release preparation](../rag_corpus.md). Its new hashes and retrieval
results belong to a different corpus and must not be substituted for the
frozen experimental numbers.

## 5. Dashboard and engineering scope

The local Streamlit assistant provides two explicit modes: image catalog
operations with a confirmation boundary, and document source lookup.
The shared dark navy UI refresh applies to all eight pages and preserves
the existing specialist score and provenance displays. Automated tests
exercise mocked UI paths and server contracts; a local interactive
smoke test validates the connected services separately.

The final release checks also include code quality, regression tests,
optional dependency and PostgreSQL CI jobs, and a fresh release-document
index/API smoke. These should be completed before tagging v0.3.0.
No production deployment, authentication, public multi-user isolation,
free-form reliable factual synthesis or general-purpose agent execution
is claimed. Further work includes wider held-out and human-reviewed
evaluation, more difficult negative controls, stronger answer grounding,
and successful HTTP fallback inference under appropriate resources.
## 6. Final v0.3.0 release validation

Validation performed on 18 December 2026 using the local CPU evaluation environment and the updated release documentation corpus.

### Automated regression tests

| Check | Result |
| --- | --- |
| Python dependency check | Passed |
| Ruff lint and formatting | Passed |
| Python compilation | Passed |
| Regression tests | 1599 passed |
| Skipped tests | 73 |
| Subtests | 281 passed |
| Failures and errors | 0 |

### Release document corpus and indexing

| Measurement | Result |
| --- | ---: |
| Source documents | 12 |
| Document chunks | 148 |
| Embedding dimensions | 384 |
| Initial vector insertions | 148 |
| Repeated vector insertions | 0 |
| Truncated token overflows | 0 |

The release corpus was indexed separately from the frozen experimental corpus. Repeated indexing reused the embedding cache without inserting duplicate vectors.

### Release document retrieval

| Method | Hit@5 | Recall@5 | MRR@5 | NDCG@5 |
| --- | ---: | ---: | ---: | ---: |
| BM25 | 0.5833 | 0.5000 | 0.2986 | 0.3370 |
| Dense | 0.6667 | 0.5833 | 0.4722 | 0.4573 |
| Hybrid RRF | 0.7500 | 0.6667 | 0.4194 | 0.4370 |

Hybrid retrieval achieved the highest Hit@5 and Recall@5, while dense retrieval achieved the highest MRR@5 and NDCG@5. These measurements use the updated documentation corpus and must be distinguished from the frozen experimental results.

### End-to-end validation

- Verified FastAPI application version 0.3.0.
- Validated document retrieval, source integrity and experimental QA mode restrictions.
- Validated six visual assistant tools and eight controlled database queries.
- Verified explicit confirmation, cancellation and replay protection.
- Confirmed that database inventories and document artifacts remained unchanged.
- Successfully exercised the local interactive AI Assistant dashboard.

The final smoke tests used rules-based routing and document search mode. They do not establish reliable general-purpose LLM reasoning or generated-answer accuracy.