# Local document embeddings and retrieval

This stage extends the verified, allow-listed Markdown corpus. It does not
modify PostgreSQL, the asset catalog, the existing image-vector collections,
or the generation and assistant APIs.

## Encoder contract

- Model: `sentence-transformers/all-MiniLM-L6-v2`.
- Hugging Face revision: `c9745ed1d9f207416be6d2e6f8de32d1f16199bf`.
- Model card: <https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2>.
- CPU float32, masked mean pooling, 384-dimensional L2-normalized embeddings.
- The model's 256-token sentence-transformer input length is respected,
  including special tokens. Text exceeding that length is split into contiguous
  token windows. Their normalized embeddings are combined with content-token
  count weights and normalized again. This is a project-specific aggregation
  policy, not the standard single-window truncation behavior.
- Both documents and questions use the same encoder; no GPU or LLM generation
  is required. Model files must be cached locally unless the operator explicitly
  passes `--allow-download`. Only safetensors weights are loaded, with remote
  code disabled.

## Storage and reproducibility

Before indexing or evaluation, the artifacts are rebuilt from the declared
source files and benchmark specification and compared with the stored artifacts.
A changed source or reference causes verification to fail rather than silently
using stale text.

The corpus hash, encoder contract and ordered chunk IDs determine the index
identity. A verified float32 NumPy embedding cache and its manifest are stored
under `outputs/evaluation/rag_v040/indexes/<index_sha256>/`. The file hash and
embedding invariants are checked on reuse. A partial or corrupt cache is
rejected; there is no automatic deletion or replacement.

Document points live in the independent local Qdrant store
`outputs/evaluation/rag_v040/document_vector_store`, in collections named
`rag_docs_<index_sha256>`. Point IDs are deterministic UUIDs derived from
chunk IDs. Payloads contain only the chunk ID and index identity; source text
and line references are resolved through the verified corpus. Existing points
are checked before missing points are inserted. A complete rerun reuses the
vector cache and inserts zero points. Older versions are retained. The scripts
reject non-document collections in the dedicated store and do not open image
vector storage.

## Evaluation

The authored benchmark from the corpus step is evaluated with:

- BM25 lexical retrieval: ASCII alphanumeric case-folded terms, k1=1.5, b=0.75.
- Dense retrieval: exact Qdrant cosine search, checked against NumPy scores.
- Hybrid retrieval: equal-weight reciprocal rank fusion, constant 60.

Report macro-averaged Hit@K, Recall@K, reciprocal rank (MRR@K), and binary
NDCG@K at K=1,3,5,10 on the answerable questions. Reference chunks are the
ones containing the authored anchor, including overlapping matches. The
benchmark measures recovery of these anchors, not exhaustive semantic
relevance. Unanswerable controls retain retrieved candidates and scores but
are not assigned recall metrics; retrieval alone cannot establish
answerability. Scores from different methods are not comparable probabilities.
No retrieval configuration is tuned on these questions.

The report lists retrieved chunk IDs, source paths relative to the project,
and inclusive line ranges. The small curated benchmark is exploratory and
does not measure generated answer accuracy or citation entailment.

## Commands

From the repository root, after [preparing the current release corpus](rag_corpus.md):
the commands below use the new release artifact directory. Historical
metrics were measured in `outputs/evaluation/rag` against the frozen
source revision; also preserve the v0.3.0 index in `outputs/evaluation/rag_v030`. The download flag is
only for a missing cached model; otherwise omit it and run offline.

```powershell
python -m scripts.evaluate_document_retrieval --artifact-dir outputs/evaluation/rag_v040 --lexical-only
python -m scripts.build_document_index --artifact-dir outputs/evaluation/rag_v040 --allow-download
python -m scripts.build_document_index --artifact-dir outputs/evaluation/rag_v040
python -m scripts.evaluate_document_retrieval --artifact-dir outputs/evaluation/rag_v040
```

All generated artifacts remain under the ignored outputs directory. Keep the
backend stopped while working with local Qdrant storage. No generated model
weights, caches, or document vectors should be committed to Git.
