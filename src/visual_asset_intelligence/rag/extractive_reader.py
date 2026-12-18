"""Local SQuAD2 reader: bounded answer spans and explicit null-score comparison."""

import hashlib
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from visual_asset_intelligence.rag.grounding import (
    ABSTENTION,
    citation_for,
    validate_question,
)

MODEL_ID = "deepset/roberta-base-squad2"
MODEL_REVISION = "6586f300b3b57ae5b33869656fb788a1606ecf26"
WEIGHTS_SHA256 = "ac5db66fdcfecb400345d09787b71009d60805ef9883451071669cf951b5e2c7"
MODEL_FILES = (
    "config.json",
    "model.safetensors",
    "merges.txt",
    "vocab.json",
    "special_tokens_map.json",
    "tokenizer_config.json",
)
MAX_INPUT_TOKENS = 384
MAX_QUESTION_TOKENS = 128
MAX_ANSWER_TOKENS = 32
MAX_ANSWER_CHARS = 240
WINDOW_STRIDE = 64
DEFAULT_MARGIN = 3.0
SENSITIVITY_MARGINS = (0.0, 3.0, 6.0, 9.0)
READER_VERSION = "roberta-squad2-span-null-margin-v1"


@dataclass(frozen=True)
class SpanCandidate:
    evidence_id: int
    start: int
    end: int
    span_score: float
    null_score: float

    @property
    def margin(self):
        return self.span_score - self.null_score


def resolve_snapshot(*, allow_download=False):
    from huggingface_hub import snapshot_download

    path = Path(
        snapshot_download(
            repo_id=MODEL_ID,
            revision=MODEL_REVISION,
            local_files_only=not allow_download,
            allow_patterns=list(MODEL_FILES),
            max_workers=1,
        )
    )
    if path.name != MODEL_REVISION or not all(
        (path / name).is_file() for name in MODEL_FILES
    ):
        raise RuntimeError("The pinned question-answering snapshot is incomplete.")
    with (path / "model.safetensors").open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != WEIGHTS_SHA256:
        raise RuntimeError("Question-answering checkpoint hash mismatch.")
    return path


def require_resources():
    import psutil

    available = psutil.virtual_memory().available / 1024**3
    if available < 3.0:
        raise RuntimeError("Less than 3 GiB available RAM. Close other applications.")
    return available


def _span_order(candidate):
    return (-candidate.margin, candidate.start, candidate.end)


def best_window_span(evidence_id, text, offsets, sequence_ids, starts, ends, cls):
    """Choose one valid context-only span. CLS is the SQuAD2 null candidate.

    The model's start/end logits are never interpreted as calibrated probability.
    Offsets are relative to the original passage, not decoded token strings.
    """
    starts = np.asarray(starts, dtype=np.float64)
    ends = np.asarray(ends, dtype=np.float64)
    length = len(sequence_ids)
    if (
        starts.shape != (length,)
        or ends.shape != (length,)
        or len(offsets) != length
        or not np.isfinite(starts).all()
        or not np.isfinite(ends).all()
        or not 0 <= cls < length
        or sequence_ids[cls] is not None
    ):
        raise ValueError("Invalid QA token alignment or logits.")
    null_score = float(starts[cls] + ends[cls])
    best = None
    for i, sequence in enumerate(sequence_ids):
        if sequence != 1:
            continue
        left, token_end = offsets[i]
        if not 0 <= left < token_end <= len(text):
            continue
        for j in range(i, min(i + MAX_ANSWER_TOKENS, length)):
            if sequence_ids[j] != 1:
                break
            token_start, right = offsets[j]
            if not 0 <= token_start < right <= len(text):
                continue
            if token_start < left or not 0 < right - left <= MAX_ANSWER_CHARS:
                continue
            start, end = left, right
            while start < end and text[start].isspace():
                start += 1
            while end > start and text[end - 1].isspace():
                end -= 1
            if start == end or not any(c.isalnum() for c in text[start:end]):
                continue
            candidate = SpanCandidate(
                evidence_id, start, end, float(starts[i] + ends[j]), null_score
            )
            if best is None or _span_order(candidate) < _span_order(best):
                best = candidate
    return best


class LocalExtractiveReader:
    """Load RoBERTa only after MiniLM and the document collection are closed."""

    def __init__(self, *, allow_download=False, threads=4):
        if type(threads) is not int or not 1 <= threads <= 8:
            raise ValueError("threads must be between 1 and 8.")
        available = require_resources()
        snapshot = resolve_snapshot(allow_download=allow_download)
        import torch
        import transformers
        from transformers import AutoModelForQuestionAnswering, AutoTokenizer

        require_resources()
        torch.set_num_threads(threads)
        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(
            str(snapshot), local_files_only=True, trust_remote_code=False, use_fast=True
        )
        if not self.tokenizer.is_fast or self.tokenizer.cls_token_id is None:
            raise RuntimeError("The reader needs a fast tokenizer with CLS.")
        self.model = (
            AutoModelForQuestionAnswering.from_pretrained(
                str(snapshot),
                local_files_only=True,
                trust_remote_code=False,
                use_safetensors=True,
                torch_dtype=torch.float32,
            )
            .to("cpu")
            .eval()
        )
        self.provenance = {
            "model": MODEL_ID,
            "revision": MODEL_REVISION,
            "weights_sha256": WEIGHTS_SHA256,
            "reader_version": READER_VERSION,
            "device": "cpu",
            "dtype": "float32",
            "runtime": {
                "torch": torch.__version__,
                "transformers": transformers.__version__,
                "threads": threads,
            },
            "initial_available_ram_gib": available,
            "max_input_tokens": MAX_INPUT_TOKENS,
            "max_answer_tokens": MAX_ANSWER_TOKENS,
            "window_stride": WINDOW_STRIDE,
        }

    def candidates(self, question, passages, *, batch_size=4):
        question = validate_question(question)
        if type(batch_size) is not int or not 1 <= batch_size <= 16:
            raise ValueError("batch_size must be between 1 and 16.")
        query_ids = self.tokenizer(question, add_special_tokens=False)["input_ids"]
        if not 1 <= len(query_ids) <= MAX_QUESTION_TOKENS:
            raise ValueError("Reader question exceeds its token budget.")
        best = {}
        window_count = 0
        for start in range(0, len(passages), batch_size):
            group = passages[start : start + batch_size]
            encoding = self.tokenizer(
                [question] * len(group),
                [p.text for p in group],
                truncation="only_second",
                max_length=MAX_INPUT_TOKENS,
                stride=WINDOW_STRIDE,
                return_offsets_mapping=True,
                return_overflowing_tokens=True,
                padding=True,
                return_tensors="pt",
            )
            mapping = encoding["overflow_to_sample_mapping"].tolist()
            offsets = encoding["offset_mapping"].tolist()
            if set(mapping) != set(range(len(group))) or len(mapping) > 4 * len(group):
                raise ValueError("Unexpected reader window mapping.")
            seq_ids = [encoding.sequence_ids(i) for i in range(len(mapping))]
            with self.torch.inference_mode():
                outputs = self.model(
                    input_ids=encoding["input_ids"],
                    attention_mask=encoding["attention_mask"],
                )
            starts = outputs.start_logits.cpu().numpy()
            ends = outputs.end_logits.cpu().numpy()
            for row, owner in enumerate(mapping):
                passage = group[owner]
                cls = (
                    encoding["input_ids"][row]
                    .tolist()
                    .index(self.tokenizer.cls_token_id)
                )
                candidate = best_window_span(
                    passage.evidence_id,
                    passage.text,
                    offsets[row],
                    seq_ids[row],
                    starts[row],
                    ends[row],
                    cls,
                )
                if candidate is not None:
                    previous = best.get(candidate.evidence_id)
                    if previous is None or (
                        _span_order(candidate) < _span_order(previous)
                    ):
                        best[candidate.evidence_id] = candidate
            window_count += len(mapping)
        return list(best.values()), {"passages": len(passages), "windows": window_count}

    def close(self):
        self.model = None
        self.tokenizer = None


def render_reader_answer(corpus, passages, candidates, *, threshold=DEFAULT_MARGIN):
    """Return one verified span and its original evidence, or explicit abstention."""
    if not math.isfinite(threshold) or threshold < 0:
        raise ValueError("Expected finite nonnegative threshold.")
    by_id = {p.evidence_id: p for p in passages}
    if len(by_id) != len(passages):
        raise ValueError("Duplicate passage IDs.")
    seen = set()
    for candidate in candidates:
        passage = by_id.get(candidate.evidence_id)
        if (
            passage is None
            or type(candidate.evidence_id) is not int
            or candidate.evidence_id in seen
            or type(candidate.start) is not int
            or type(candidate.end) is not int
            or not 0 <= candidate.start < candidate.end <= len(passage.text)
            or candidate.end - candidate.start > MAX_ANSWER_CHARS
            or not math.isfinite(candidate.margin)
            or not passage.text[candidate.start : candidate.end].strip()
        ):
            raise ValueError("Invalid reader candidate.")
        seen.add(candidate.evidence_id)
        citation_for(passage, corpus)
    ordered = sorted(
        candidates,
        key=lambda c: (
            -c.margin,
            by_id[c.evidence_id].retrieval_rank,
            c.start,
            c.end,
            c.evidence_id,
        ),
    )
    best = ordered[0] if ordered else None
    diagnostics = {
        "threshold": threshold,
        "best_margin": None if best is None else best.margin,
        "scored_passages": len(candidates),
        "candidates": [
            {**asdict(candidate), "margin": candidate.margin} for candidate in ordered
        ],
    }
    # Preserve the C1 evidence-passage contract for paired evaluation.
    if best is None or best.margin <= threshold:
        return {
            "status": "abstained",
            "reason": "no_supported_evidence",
            "answer": ABSTENTION,
            "short_answer": None,
            "answer_span": None,
            "answer_mode": "abstention",
            "citations": [],
            "trace": [],
            "reader": diagnostics,
        }
    passage = by_id[best.evidence_id]
    citation = citation_for(passage, corpus)
    excerpt = passage.text[best.start : best.end]
    return {
        "status": "answered",
        "answer": passage.text,
        "short_answer": excerpt,
        "answer_span": {
            "text": excerpt,
            "source": passage.source,
            "source_sha256": passage.source_sha256,
            "chunk_id": passage.chunk_id,
            "char_start": passage.char_start + best.start,
            "char_end": passage.char_start + best.end,
            "line_start": passage.line_start + passage.text.count("\n", 0, best.start),
            "line_end": passage.line_start + passage.text.count("\n", 0, best.end - 1),
        },
        "answer_mode": "extractive_reader",
        "citations": [citation],
        "trace": [],
        "reader": diagnostics,
    }
