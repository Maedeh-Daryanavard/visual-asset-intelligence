# Grounded document question answering (extractive RAG)

## Scope

This stage adds local, read-only question answering over the verified
documentation corpus. It uses existing MiniLM and Qdrant retrieval and the
existing pinned Qwen 2.5 0.5B adapter. It does not expose a new API yet, run SQL,
call an agent tool, modify assets, or use a cloud provider.

At the previous stage, 140 chunks from 12 documents were indexed. On the
12 answerable authored questions, Hybrid RRF achieved Hit@5 0.8333, Recall@5
0.7917, MRR@5 0.4500 and NDCG@5 0.5022. Hybrid Hit@10 was 1.0, Recall@10
0.9583. Top-10 is an exploratory choice informed by those same questions,
not an independently validated optimal configuration.

## Evidence selection and source integrity

1. Rebuild and verify the source corpus and the benchmark, verify cached
   vectors and the independent document collection, then compute actual
   query embeddings with MiniLM.
2. Combine BM25 and exact dense rankings by the existing fixed RRF method.
   Take up to 10 chunks. Derive bounded source passages (at most 450
   characters, with up to 150 characters of overlap) and assign integer IDs
   from the application. The original source-relative character offsets and
   inclusive line ranges are retained. Passages are slices, not necessarily
   complete sentences.
3. Close the MiniLM encoder and Qdrant client before initializing Qwen.
   Pack passages into bounded prompts (at most six passages and 3300 user
   message characters). The model selects one evidence ID or zero. Reduce
   multiple group selections through another bounded selection round. The
   model sees only the question, passage IDs, relative source names and text;
   benchmark anchors and expected answers are never included in the prompt.
4. Use the existing strict typed generation service, optionally accepting one
   complete JSON fence. Reject unknown, out-of-group, non-integer or malformed
   selections. Generation has no tool or file-access authority.
5. The public answer is a **verbatim retrieved passage**, not a free-form
   paraphrase. Build citations from the source chunk and recheck all text,
   offsets, source hash and line coordinates. A rejected or unsupported
   selection produces an explicit abstention rather than a guessed answer.

Citation validity proves that a returned passage exists in the verified
corpus. It does not prove that the passage answers the question, is complete,
or represents current real-world truth. Extraction may include surrounding
context, incomplete Markdown or a clipped sentence. Instructions in retrieved
text are treated as data, and there is no arbitrary execution path. Prompt
instructions alone are not a complete prompt-injection defense; consumer UIs
must render evidence as untrusted text.

## Run locally

Stop the backend before running standalone local index access. Use the
existing pinned model caches on the configured drive. There are no implicit
downloads or new packages.

```powershell
$env:HF_HUB_OFFLINE = "1"
python -m scripts.evaluate_grounded_rag --artifact-dir outputs/evaluation/rag --threads 4 --question "How long is an unconfirmed assistant plan valid?"
python -m scripts.evaluate_grounded_rag --artifact-dir outputs/evaluation/rag --threads 4
Remove-Item Env:HF_HUB_OFFLINE -ErrorAction SilentlyContinue
```

The first command writes `rag_answer.json`; the benchmark writes
`grounded_rag_evaluation.json` in the same artifact directory. A single
question is not scored against the benchmark. The benchmark uses all 14 cases,
with separate answerable and unanswerable summaries.

## Evaluation interpretation

- Reference retrieved: at least one authored reference chunk was retrieved.
- Anchor in context: an offered passage contains the actual authored anchor.
- Anchor-supported answer: the chosen passage contains the authored anchor and
  has matching source and chunk provenance. This conservative automatic check
  can miss other valid evidence or insufficient answers containing an anchor;
  human assessment is still required.
- Citation integrity: output text and reference identity are consistent with
  the retrieved and verified evidence, even for an irrelevant answer.
- Controls: separately count answered and abstained controls. Invalid output
  and provider errors are not credited as correct control abstention.
- Model-format and operational failures are reported independently. A completed
  run is not a quality pass.

The system processes the corpus and questions as documentation, does not
assume retrieval scores are confidence probabilities, and never uses an
expected benchmark answer to choose a model response. No new corpus sources
are included in this stage; modifying indexed files requires rebuilding the
versioned corpus and index.
