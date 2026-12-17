"""Read the published aggregate benchmark without contacting models or databases."""

from pathlib import Path

from pydantic import BaseModel, Field, FiniteFloat, model_validator

SUMMARY_PATH = (
    Path(__file__).resolve().parents[1] / "docs" / "evaluation" / "summary.json"
)

METHOD_LABELS = {
    "M1": "Visual DINOv2",
    "M2": "CLIP text",
    "M3": "Hybrid RRF",
    "M4": "Hybrid + aesthetic",
    "M5": "Hybrid + aesthetic + context",
    "M6": "Hybrid + aesthetic + context + preferences",
}


class PredictionMetrics(BaseModel):
    srcc: FiniteFloat
    plcc: FiniteFloat
    mae: FiniteFloat
    rmse: FiniteFloat


class AttributeMetrics(BaseModel):
    srcc: FiniteFloat | None = None
    mae: FiniteFloat | None = None


class SceneMetrics(BaseModel):
    sample_count: int = Field(ge=0)
    accuracy: FiniteFloat
    balanced_accuracy: FiniteFloat
    macro_f1: FiniteFloat
    weighted_f1: FiniteFloat
    labels: list[str]
    confusion_matrix: list[list[int]]

    @model_validator(mode="after")
    def validate_matrix(self):
        size = len(self.labels)
        if (
            not size
            or len(set(self.labels)) != size
            or len(self.confusion_matrix) != size
            or any(len(row) != size for row in self.confusion_matrix)
            or any(value < 0 for row in self.confusion_matrix for value in row)
            or sum(map(sum, self.confusion_matrix)) != self.sample_count
        ):
            raise ValueError("Invalid scene confusion matrix.")
        return self


class QualityRow(BaseModel):
    method: str
    k: int = Field(gt=0)
    ndcg: FiniteFloat
    precision: FiniteFloat
    recall: FiniteFloat
    mean_aesthetic: FiniteFloat
    scene_match: FiniteFloat


class PreferenceRow(BaseModel):
    profile: str
    preference_match: FiniteFloat
    control_preference_match: FiniteFloat
    ndcg: FiniteFloat
    mean_aesthetic: FiniteFloat


class PairedEffect(BaseModel):
    method: str
    control: str
    profile: str | None = None
    metric: str
    delta: FiniteFloat
    ci95: tuple[FiniteFloat, FiniteFloat]
    without_other: FiniteFloat

    @model_validator(mode="after")
    def validate_interval(self):
        if self.ci95[0] > self.ci95[1]:
            raise ValueError("Invalid confidence interval.")
        return self


class TimingRow(BaseModel):
    method: str
    mean_ms: FiniteFloat = Field(ge=0)
    median_ms: FiniteFloat = Field(ge=0)
    p95_ms: FiniteFloat = Field(ge=0)
    p99_ms: FiniteFloat = Field(ge=0)
    throughput_rps: FiniteFloat = Field(ge=0)
    requests: int = Field(gt=0)
    ranking_matches: int = Field(ge=0)


class EvaluationSummary(BaseModel):
    status: str
    dataset: str
    asset_count: int = Field(gt=0)
    scene_reference_count: int = Field(ge=0)
    aesthetic_model: str
    aesthetic_model_version: str
    query_counts: dict[str, int]
    candidate_k: int = Field(gt=0)
    rrf_k: int = Field(gt=0)
    cutoffs: list[int]
    overall_prediction: PredictionMetrics
    attribute_prediction: dict[str, AttributeMetrics]
    mean_attribute_srcc: FiniteFloat
    scene_classification: SceneMetrics
    paired_quality: list[QualityRow]
    personalized_quality_at_5: list[PreferenceRow]
    paired_effects_at_5: list[PairedEffect]
    bootstrap_resamples: int = Field(gt=0)
    benchmark_scope: str
    benchmark_profile: str
    benchmark_threads: int = Field(gt=0)
    benchmark_requests: int = Field(gt=0)
    benchmark_summary: list[TimingRow]
    limitations: list[str]

    @model_validator(mode="after")
    def validate_report(self):
        expected = {(method, k) for method in METHOD_LABELS for k in self.cutoffs}
        actual = {(row.method, row.k) for row in self.paired_quality}
        if (
            self.status != "passed"
            or not self.cutoffs
            or len(set(self.cutoffs)) != len(self.cutoffs)
            or actual != expected
            or len(self.paired_quality) != len(expected)
            or self.scene_reference_count != self.scene_classification.sample_count
            or self.scene_reference_count > self.asset_count
            or {row.method for row in self.benchmark_summary} != set(METHOD_LABELS)
            or len(self.benchmark_summary) != len(METHOD_LABELS)
            or any(row.ranking_matches > row.requests for row in self.benchmark_summary)
            or sum(row.requests for row in self.benchmark_summary)
            != self.benchmark_requests
            or not self.personalized_quality_at_5
        ):
            raise ValueError("Published benchmark is incomplete or inconsistent.")
        return self


def load_evaluation_summary(path=SUMMARY_PATH):
    """Validate the checked-in JSON. Missing or invalid reports are not fabricated."""
    return EvaluationSummary.model_validate_json(Path(path).read_bytes())


def rows_at_cutoff(summary, k):
    if k not in summary.cutoffs:
        raise ValueError("Unsupported cutoff.")
    return [row.model_dump() for row in summary.paired_quality if row.k == k]
