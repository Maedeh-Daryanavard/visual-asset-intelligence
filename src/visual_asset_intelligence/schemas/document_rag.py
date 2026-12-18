"""Public contract for bounded local documentation search and experimental QA."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

RagMode = Literal["search", "experimental_qa"]
Hash = Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class RagQuery(StrictModel):
    question: str = Field(min_length=1, max_length=512)
    mode: RagMode = "search"

    @field_validator("question")
    @classmethod
    def validate_question(cls, value):
        if not value.strip() or any(ord(ch) < 32 and ch not in "\n\t" for ch in value):
            raise ValueError("Expected a bounded nonempty question.")
        return value.strip()


class RagConfig(StrictModel):
    enabled: bool = False
    experimental_qa_enabled: bool = False
    status: Literal["disabled", "configured"] = "disabled"
    default_mode: Literal["search"] = "search"
    top_k: Literal[10] = 10
    offline_only: Literal[True] = True
    retrieval: Literal["hybrid_rrf"] = "hybrid_rrf"
    reader_model: str | None = None
    reader_margin: float | None = None


class SourceExcerpt(StrictModel):
    evidence_id: int = Field(ge=1, le=128)
    chunk_id: Hash
    source: str = Field(min_length=1, max_length=240)
    source_sha256: Hash
    char_start: int = Field(ge=0)
    char_end: int = Field(gt=0)
    line_start: int = Field(ge=1)
    line_end: int = Field(ge=1)
    retrieval_rank: int = Field(ge=1, le=10)
    retrieval_score: float
    text: str = Field(min_length=1, max_length=1600)

    @model_validator(mode="after")
    def check_offsets(self):
        if self.char_end - self.char_start != len(
            self.text
        ) or self.line_end != self.line_start + self.text.count("\n"):
            raise ValueError("Inconsistent excerpt coordinates.")
        return self


class AnswerSpan(StrictModel):
    text: str = Field(min_length=1, max_length=240)
    source: str = Field(min_length=1, max_length=240)
    source_sha256: Hash
    chunk_id: Hash
    char_start: int = Field(ge=0)
    char_end: int = Field(gt=0)
    line_start: int = Field(ge=1)
    line_end: int = Field(ge=1)


class ReaderInfo(StrictModel):
    model: str
    revision: str
    threshold: float
    best_margin: float | None
    context: Literal["split-passages-v1"] = "split-passages-v1"


class RagResponse(StrictModel):
    question: str
    mode: RagMode
    status: Literal["search_results", "answered", "abstained"]
    answer: str | None = None
    answer_span: AnswerSpan | None = None
    citations: list[SourceExcerpt] = Field(default_factory=list, max_length=1)
    related_sources: list[SourceExcerpt] = Field(max_length=10)
    related_sources_notice: str
    answer_notice: str | None = None
    reader: ReaderInfo | None = None
    corpus_sha256: Hash
    index_sha256: Hash
    elapsed_ms: float = Field(ge=0)

    @model_validator(mode="after")
    def check_answer_contract(self):
        ranks = [source.retrieval_rank for source in self.related_sources]
        if ranks != list(range(1, len(ranks) + 1)) or len(
            {source.chunk_id for source in self.related_sources}
        ) != len(ranks):
            raise ValueError("Invalid source ranking.")
        if self.mode == "search":
            if self.status != "search_results" or self.reader is not None:
                raise ValueError("Search mode cannot publish a reader answer.")
        elif self.status == "search_results" or self.reader is None:
            raise ValueError("QA mode needs an explicit reader outcome.")

        if self.status != "answered":
            if (
                self.answer is not None
                or self.answer_span is not None
                or self.citations
            ):
                raise ValueError("Unanswered requests cannot have answer citations.")
            return self

        if (
            self.answer is None
            or self.answer_span is None
            or len(self.citations) != 1
            or self.reader is None
            or self.reader.best_margin is None
            or self.reader.best_margin <= self.reader.threshold
        ):
            raise ValueError("Missing supported answer record.")
        span = self.answer_span
        citation = self.citations[0]
        left = span.char_start - citation.char_start
        right = span.char_end - citation.char_start
        if (
            not 0 <= left < right <= len(citation.text)
            or span.text != citation.text[left:right]
            or self.answer != span.text
            or span.chunk_id != citation.chunk_id
            or span.source != citation.source
            or span.source_sha256 != citation.source_sha256
            or span.line_start
            != citation.line_start + citation.text.count("\n", 0, left)
            or span.line_end
            != citation.line_start + citation.text.count("\n", 0, right - 1)
        ):
            raise ValueError("Answer text and citation coordinates differ.")
        # Verify that the exact cited passage is part of a retrieved full chunk.
        matches = [
            source
            for source in self.related_sources
            if source.chunk_id == citation.chunk_id
        ]
        if len(matches) != 1:
            raise ValueError("Citation is not a retrieved source.")
        parent = matches[0]
        left = citation.char_start - parent.char_start
        right = citation.char_end - parent.char_start
        if (
            not 0 <= left < right <= len(parent.text)
            or parent.text[left:right] != citation.text
            or parent.source != citation.source
            or parent.source_sha256 != citation.source_sha256
            or parent.retrieval_rank != citation.retrieval_rank
            or parent.retrieval_score != citation.retrieval_score
            or citation.line_start
            != parent.line_start + parent.text.count("\n", 0, left)
            or citation.line_end
            != parent.line_start + parent.text.count("\n", 0, right - 1)
        ):
            raise ValueError("Citation does not match the retrieved source.")
        return self
