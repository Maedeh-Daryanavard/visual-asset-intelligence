# Evidence-first document assistance and full-chunk reader comparison

## Observed development results

The paired local Qwen and RoBERTa experiments used the same 140-chunk corpus,
14 authored questions (12 answerable and two unanswerable controls), and
top-10 hybrid RRF retrieval. Neither experiment had operational failures:

| Metric | Qwen evidence selection | RoBERTa split passages |
| --- | ---: | ---: |
| Answerable references in retrieved context | 12/12 | 12/12 |
| Answerable questions answered | 12/12 | 3/12 |
| Answerable responses containing authored anchor | 2/12 | 2/12 |
| Unanswerable controls correctly abstained | 0/2 | 2/2 |
| Citation record integrity | 14/14 | 14/14 |
| Wall-clock evaluation (seconds) | 442.7 | 57.8 |

The reader gave exact spans for all three selected answers. Two spans were
inside the authored anchor. The third cited a different document and requires
semantic review. Its correct control abstention is encouraging but two controls
are too few to establish robust abstention. The different inference pipelines
and one run each do not establish a general model speed comparison.

With reader margins of 0, 3, 6, 9, the anchor-support counts were respectively
4, 2, 0, 0 out of 12. All four settings abstained on both controls. These are
exploratory development measurements, not an independent test and not answer
accuracy. The default margin stays fixed at 3.0, not a calibrated probability.

## One bounded context experiment

The Qwen selection prompts split each indexed chunk into 450-character
passages. The first RoBERTa comparison retained those passages to control the
experiment. The new experiment instead passes each original retrieved chunk
(with the existing 900-character corpus cap) to the same pinned reader.
More surrounding text may help the reader resolve references and technical
terminology; this is a hypothesis, not a claimed improvement.

The full-chunk experiment keeps the corpus, benchmark, index, ranked chunk
IDs, checkpoint, reader implementation and margin fixed. The same tokenizer
token limit and overlap-window handling apply. No new model downloads,
dependency changes, document edits, embedding generation, or indexing are
needed. The old reports remain unchanged. The output is stored separately.

## Evidence-first contract for the assistant

The reusable response function defaults to document search without the reader.
It returns exact source-verified excerpts in retrieval order, with
relative source, SHA-256, chunk ID, line and character offsets. These are
**retrieved sources, not verified answers**. The optional extractive reader
produces a separate answer, citation and exact span only when its margin
passes the fixed threshold. If it abstains, the answer citation list is empty;
retrieved excerpts remain available. No top-ranked excerpt is silently
promoted to an answer. Retrieval relevance and answer quality remain distinct.

This makes document lookup usable even when the small readers cannot answer.
The subsequent document API and dashboard use source search as the default.
Extractive answering is explicitly experimental; the API uses the split-passage
reader rather than the offline full-chunk reader.

Only answerable cases contribute to the reference-in-results hit counts.
Unknown questions may still return related or unrelated excerpts; those
are never counted as correct answers. Source-result integrity, reference
discovery, answer-span integrity and actual answer correctness are separate.

## Run

Stop any backend holding local Qdrant storage. Use the existing cached
MiniLM and RoBERTa snapshots and set HF_HUB_OFFLINE=1.

```powershell
python -m scripts.evaluate_full_chunk_reader --artifact-dir outputs/evaluation/rag --threads 4 --batch-size 4 --baseline outputs/evaluation/rag/reader_evaluation.json
```

The report is `outputs/evaluation/rag/full_chunk_reader_evaluation.json`.
It verifies paired retrieval before scoring the reader. Both older reports
are preserved. Model quality is not inferred from a successful exit code.
Do not optimize the margin or hardcode the authored answers. The final
18-case fresh-question experiment has been completed on the frozen corpus:
10/12 answerable reference hits at ten, 3/12 answerable questions answered
with spans inside anchors, 6/6 correct control abstentions, and 18/18
citation/span integrity checks. These are exploratory aggregate results,
not general semantic answer accuracy. See [Phase 3 evaluation](evaluation/phase3_results.md)
for provenance and frozen-source reproduction. Current release documentation
has a separate corpus/index; do not run the historical command directly
against stale artifacts with changed source files.
