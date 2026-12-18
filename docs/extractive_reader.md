# Grounded QA quality improvement: a specialized extractive reader

## Why another reader?

The Qwen 2.5 0.5B evidence-selection experiment completed all 14 questions
without operational or JSON errors. It retrieved the authored reference for
all 12 answerable questions and retained the anchor in the offered context.
However, it selected anchor-supporting evidence for only 2/12 answerable
questions, and answered both unanswerable controls. All 14 results had
structurally valid citations. The final output selected evidence ID 8 for
12/14 questions. The full benchmark took about 443 seconds locally.

These observations motivate a task-specific reader. They are not a general
claim about Qwen models. Preserve the existing Qwen implementation and its
original ignored benchmark report as the comparative baseline. No retrieval
settings, document contents, reference anchors or original results are changed.

## Model and reproducibility

- Model: `deepset/roberta-base-squad2`
- Revision: `6586f300b3b57ae5b33869656fb788a1606ecf26`
- Model card: <https://huggingface.co/deepset/roberta-base-squad2>
- Pinned tree: <https://huggingface.co/deepset/roberta-base-squad2/tree/6586f300b3b57ae5b33869656fb788a1606ecf26>
- Model license: CC BY 4.0 (deepset; see upstream model card).
- The approximately 496 MB safetensors checkpoint is verified using the
  published SHA-256 `ac5db66fdcfecb400345d09787b71009d60805ef9883451071669cf951b5e2c7`.
- Model loading is CPU float32, with remote code disabled and safetensors
  required. Only required checkpoint/tokenizer/configuration files are
  downloaded, and only with explicit operator permission.
- The MiniLM runtime and local Qdrant client are closed before reader loading.
  Qwen is not loaded by this reader.

## Method

The reader receives the same top-10 Hybrid RRF chunks and the same bounded
passages used by the prior Qwen experiment. The model was fine-tuned on
SQuAD 2.0, which includes unanswerable questions.

The question and passage are encoded together. Only context token offsets are
eligible for answer spans; CLS acts as the null candidate. Use at most 384
input tokens, with overlapping context windows for overflow, and consider
spans of at most 32 tokens and 240 characters. Question length is bounded; a
question outside the reader budget is rejected rather than silently truncated.

For each window, compute the best allowed start/end span and its logit
advantage over CLS:

```text
margin = start_logit[span_start] + end_logit[span_end]
         - start_logit[CLS] - end_logit[CLS]
```

Choose the best passage/window margin with deterministic tie breaking. Publish
the answer only when its margin exceeds the fixed exploratory threshold 3.0.
Otherwise return an explicit abstention. Scores are not calibrated
probabilities; comparing these margins across passages is a heuristic.
Searching many passages may increase false positives. SQuAD performance
does not establish performance on project documentation.

A returned record has a short exact extracted span plus its surrounding
evidence passage, relative source name, source hash, chunk ID, character
offsets and inclusive line numbers. No model-generated factual paraphrase is
presented. The reader does not access arbitrary documents, SQL, image
collections, agent tools or the network during cached inference.

## Evaluation

Use exactly the existing 12 answerable and two unanswerable authored questions.
The reader evaluates retrieval afresh, rather than consuming Qwen ranking
outputs as evidence. Optional baseline verification checks the corpus,
benchmark, index, ranked chunk IDs, passage counts and ordered question IDs.
The previous report is used only for the paired comparison after inference.

Retain the original evidence-anchor metric for comparability. Additionally
validate the exact answer span and report whether it is entirely inside the
authored anchor. This positional check is not equivalent to answer correctness;
manual review of short answers is necessary. A true citation can still be
irrelevant, incomplete or misleading.

Report the predeclared 0, 3, 6 and 9 margin sensitivity without rerunning the
reader. The reference threshold is 3.0; do not select a threshold to maximize
results on these 14 questions. They have now informed model development and
are not an independent test set. New held-out questions and more unanswered
controls are needed before stronger claims. No performance guarantee is made.

## Run locally

Stop the backend during standalone access to document vectors. From the
repository root, use the existing configured Hugging Face model cache.

```powershell
python -m scripts.evaluate_extractive_reader --artifact-dir outputs/evaluation/rag --threads 4 --batch-size 4 --allow-download --question "How long is an unconfirmed assistant plan valid?"
python -m scripts.evaluate_extractive_reader --artifact-dir outputs/evaluation/rag --threads 4 --batch-size 4 --baseline outputs/evaluation/rag/grounded_rag_evaluation.json
```

The first command writes `reader_answer.json`; the benchmark writes
`reader_evaluation.json`. Both files remain under the ignored artifact
directory. This stage introduces no dependency change and no API change.
