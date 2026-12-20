"""Opt-in document retrieval for the local API; no models loaded at import."""

import gc
import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from time import perf_counter

from visual_asset_intelligence.schemas.document_rag import (
    RagConfig,
    RagQuery,
    RagResponse,
)

_QUERY_LOCK = Lock()
READER_NOTICE = (
    "Experimental extractive answer: the cited text is verified, "
    "but relevance and factual answer correctness are not guaranteed."
)
ABSTENTION_NOTICE = (
    "The experimental reader did not select a sufficiently supported answer. "
    "Inspect the retrieved document excerpts separately."
)


class RagConfigurationError(RuntimeError):
    """Invalid or disabled operator configuration."""


class RagBusyError(RuntimeError):
    """A document retrieval operation already owns the local runtime."""


class RagModeUnavailableError(RuntimeError):
    """The requested optional reader has not been enabled."""


class RagQuestionError(ValueError):
    """The validated request exceeds a model-specific input limit."""


@dataclass(frozen=True)
class RagSettings:
    enabled: bool
    experimental_qa_enabled: bool
    artifact_dir: Path
    root: Path
    threads: int

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None):
        env = os.environ if environ is None else environ
        enabled = env.get("VAI_RAG_ENABLED", "0")
        experimental = env.get("VAI_RAG_EXPERIMENTAL_QA", "0")
        if enabled not in {"0", "1"} or experimental not in {"0", "1"}:
            raise RagConfigurationError("Expected 0 or 1 for RAG feature flags.")
        if enabled == "1" and env.get("HF_HUB_OFFLINE") != "1":
            raise RagConfigurationError("Document RAG requires offline mode.")
        value = env.get("VAI_RAG_THREADS", "4")
        if value not in {str(n) for n in range(1, 9)}:
            raise RagConfigurationError("Invalid RAG thread count.")
        root = Path.cwd()
        artifact_dir = Path(
            env.get("VAI_RAG_ARTIFACT_DIR", "outputs/evaluation/rag_v040")
        )
        return cls(
            enabled == "1",
            enabled == "1" and experimental == "1",
            artifact_dir,
            root,
            int(value),
        )

    def configuration(self):
        if not self.enabled:
            return RagConfig()
        reader_model = None
        reader_margin = None
        if self.experimental_qa_enabled:
            # Constants only; optional numerical/model dependencies stay lazy.
            from visual_asset_intelligence.rag.extractive_reader import (
                DEFAULT_MARGIN,
                MODEL_ID,
            )

            reader_model = MODEL_ID
            reader_margin = DEFAULT_MARGIN
        return RagConfig(
            enabled=True,
            experimental_qa_enabled=self.experimental_qa_enabled,
            status="configured",
            reader_model=reader_model,
            reader_margin=reader_margin,
        )


def _verified_corpus(settings):
    """Use only the operator's configured prebuilt corpus, not QA labels."""
    from visual_asset_intelligence.rag.corpus import (
        load_source_names,
        read_json,
        verify_corpus,
    )

    directory = settings.artifact_dir
    store = directory / "document_vector_store"
    # The retrieval endpoint must not create an empty store by accident.
    for path in (directory, store):
        if (
            not path.is_dir()
            or path.is_symlink()
            or getattr(path, "is_junction", lambda: False)()
        ):
            raise RagConfigurationError("Document artifacts must already exist.")
    raw = read_json(directory / "corpus.json")
    config = raw["chunking"]
    return verify_corpus(
        raw,
        settings.root,
        load_source_names(settings.root / "docs/rag_sources.json"),
        max_chars=config["max_chars"],
        overlap_chars=config["overlap_chars"],
    )


def _retrieve(settings, corpus, question):
    # This validated existing path closes MiniLM and Qdrant before returning.
    from visual_asset_intelligence.rag.grounded_runtime import prepare_contexts

    contexts, _, index_sha = prepare_contexts(
        corpus,
        settings.artifact_dir,
        [question],
        threads=settings.threads,
        batch_size=8,
    )
    if len(contexts) != 1:
        raise RuntimeError("Unexpected retrieval context count.")
    return contexts[0], index_sha


def _read_answer(settings, corpus, context, question):
    from visual_asset_intelligence.rag.extractive_reader import (
        LocalExtractiveReader,
        render_reader_answer,
    )

    reader = LocalExtractiveReader(allow_download=False, threads=settings.threads)
    try:
        try:
            candidates, _ = reader.candidates(
                question, context["passages"], batch_size=4
            )
        except ValueError as exc:
            if str(exc) == "Reader question exceeds its token budget.":
                raise RagQuestionError(
                    "Question exceeds the reader token limit."
                ) from exc
            raise
        result = render_reader_answer(corpus, context["passages"], candidates)
        info = {
            "model": reader.provenance["model"],
            "revision": reader.provenance["revision"],
            "threshold": result["reader"]["threshold"],
            "best_margin": result["reader"]["best_margin"],
        }
        return result, info
    finally:
        reader.close()
        del reader
        gc.collect()


def query_documents(settings: RagSettings, payload: RagQuery):
    """Read-only document lookup, with an opt-in experimental answer.

    The nonblocking lock is process-local and protects one RAG query at a
    time. Run one API worker; it is not a global lock on other image APIs.
    """
    if not settings.enabled:
        raise RagModeUnavailableError("Document RAG is disabled.")
    if payload.mode == "experimental_qa" and not settings.experimental_qa_enabled:
        raise RagModeUnavailableError("Experimental reader is disabled.")
    if not _QUERY_LOCK.acquire(blocking=False):
        raise RagBusyError("Document RAG is busy.")
    t0 = perf_counter()
    try:
        from visual_asset_intelligence.rag.document_answers import document_response

        corpus = _verified_corpus(settings)
        context, index_sha = _retrieve(settings, corpus, payload.question)
        # Full source chunks only for document search; retain separately from
        # any optional split-passage answer.
        search, _, _ = document_response(corpus, context["ranking"], payload.question)
        result = search
        reader_info = None
        answer_notice = None
        if payload.mode == "experimental_qa":
            result, reader_info = _read_answer(
                settings, corpus, context, payload.question
            )
            answer_notice = (
                READER_NOTICE if result["status"] == "answered" else ABSTENTION_NOTICE
            )
        return RagResponse(
            question=payload.question,
            mode=payload.mode,
            status=result["status"],
            answer=result["short_answer"],
            answer_span=result["answer_span"],
            citations=result["citations"],
            related_sources=search["related_sources"],
            related_sources_notice=search["related_sources_notice"],
            answer_notice=answer_notice,
            reader=reader_info,
            corpus_sha256=corpus["corpus_sha256"],
            index_sha256=index_sha,
            elapsed_ms=(perf_counter() - t0) * 1000,
        )
    finally:
        _QUERY_LOCK.release()
