# Local document corpus and RAG benchmark

The original Step 71.A experiments used the 12-source corpus. For v0.4.0,
regenerate the same allow-listed documents in a separate release artifact
directory after changing the README or other indexed files. Preserve both
`outputs/evaluation/rag` and `outputs/evaluation/rag_v030` for historical
reproduction. Historical hashes and evaluation results remain associated
with their source revisions; see [Phase 3 evaluation](evaluation/phase3_results.md).
The new XAI-specific guides and evaluation reports are not added to the
allowlist in this release.

Issues #74 and #75 are implemented incrementally on one branch. This first
stage produces a deterministic document corpus and authored retrieval
references. It does not yet execute an embedding model, create a vector
collection or generate an answer.

## Document scope and trust boundary

The operator selects a bounded allowlist of UTF-8 Markdown and plain-text
files. The initial allowlist, `docs/rag_sources.json`, contains twelve
existing project documents, including README, the assistant API contract,
controlled catalog queries, VLM persistence and local evaluation guides.
No directory crawl, image assets, private datasets, raw per-query reports,
credentials, PDF parsing or network fetching is needed. Arbitrary external
documents and PDF/Office parsers are outside this first implementation.

Input paths are canonical portable relative paths within a supplied source
root. Traversal, absolute paths, hidden path components, duplicate names
(case-insensitive), linked paths and unsupported extensions are rejected.
Source paths are explicitly selected by the operator, not the LLM or an HTTP
caller. These checks are not a complete filesystem security sandbox: use
a trusted local source root and do not ingest private information for a
public knowledge base. The document bytes are treated as data, not commands.
A future generation path must treat all retrieved text as untrusted evidence.

Limits: 64 source files, 256 KiB per file, 2 MiB total normalized UTF-8
document text, and 4096 chunks. Newline variants (CRLF, CR, LF) normalize
to LF; a leading UTF-8 BOM is removed. Invalid UTF-8, unsupported control
characters and whitespace-only documents fail closed.

## Chunking and citation provenance

The first chunker is character-bounded and model-independent. It prefers
line or word breaks when feasible and never exceeds its hard character cap.
Default: 900 characters per chunk and 150 characters of overlap. It may
split long lines, words, Markdown structures and tables. This is not a
tokenizer-aware semantic chunker. The embedding stage must separately
validate model-token lengths and handle any overflow explicitly.

For every passage the artifact preserves:
- a relative source path and SHA-256 of its normalized source text;
- exact half-open Python character offsets and one-based inclusive line
  ranges in that normalized text;
- a per-document ordinal, literal source text and stable SHA-256 chunk ID.

The chunk ID incorporates the source identity, content, offsets and chunking
configuration. Updating a document or chunk settings invalidates affected IDs.
A corpus hash covers all documents, chunks and chunk configuration. Ordering
is deterministic; no timestamp or absolute machine path is serialized.
Source coverage is defined over non-whitespace characters, not duplicated
overlap size. The full set of all source passages is stored only in ignored
local output artifacts. Each JSON file is atomically published individually;
the two files are linked by the corpus hash, not a cross-file transaction.
The verify-only mode rebuilds both artifacts from the trusted allowlist and
requires exact canonical agreement with the saved versions.

## Authored reference questions

`docs/rag_questions.json` contains 12 answerable project questions and
two deliberately unsupported controls. Each answerable case provides one
designated source and a short literal anchor that must occur entirely
within at least one chunk. The preparation script resolves all such chunk
IDs, including overlapping matches, against the **current** corpus.

The reference is a conservative evidence proxy. Other relevant passages
may exist, and the short anchor does not guarantee that the full chunk
answers every aspect of a question. The cases are authored on the project
documents, not an independent user study or a held-out population sample.
The two controls lack a designated answer in the selected documents.
Retrieval alone still returns nearest passages; later answer generation
must assess evidence sufficiency rather than treating a returned result
as proof. Questions and anchors are not included in the indexed sources.

## Prepare current release documents on Windows

From the repository root, stop the API and dashboard first. Do not write
over the frozen `outputs/evaluation/rag` or v0.3.0 release artifacts. The allowlist remains
the same 12 sources; authored question specifications and evaluation
reports are not indexed. To reproduce the historical benchmark, use its
frozen source tree instead (see the Phase 3 evaluation).

```powershell
python -m pytest tests/test_rag_corpus.py -q
python -m scripts.prepare_rag_corpus --sources docs/rag_sources.json --questions docs/rag_questions.json --output-dir outputs/evaluation/rag_v040
python -m scripts.prepare_rag_corpus --sources docs/rag_sources.json --questions docs/rag_questions.json --output-dir outputs/evaluation/rag_v040 --verify-only
```

All commands are CPU-only, require no models or additional packages, and
do not access PostgreSQL or Qdrant. The selected root defaults to the
repository working directory. To use different source documents, edit
the explicit allowlist and authored references, then regenerate. Stale
or missing reference anchors fail rather than being silently dropped.
Different document revisions legitimately produce different hashes.

After corpus preparation, build and verify the release index separately:

```powershell
$env:HF_HUB_OFFLINE = "1"
python -m scripts.build_document_index --artifact-dir outputs/evaluation/rag_v040 --threads 4 --batch-size 8
python -m scripts.build_document_index --artifact-dir outputs/evaluation/rag_v040 --threads 4 --batch-size 8
python -m scripts.evaluate_document_retrieval --artifact-dir outputs/evaluation/rag_v040 --threads 4 --batch-size 8
```

The second index build should reuse the embedding cache and insert zero
new points. The pinned encoder must already be cached; if installation is
needed, see [document retrieval](rag_retrieval.md). Keep generated artifacts
under the ignored outputs directory. Point the API at the new release
directory, with experimental QA disabled for default operation. Report
any retrieval metrics for the new corpus separately from frozen results.
A syntactically valid citation does not by itself establish factual
entailment.
