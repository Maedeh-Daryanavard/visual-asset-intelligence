"""Scene classification and context-ranking metrics."""

from dataclasses import dataclass

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

from visual_asset_intelligence.evaluation.ground_truth import (
    SCENE_LABELS,
)


@dataclass(frozen=True)
class SceneClassificationMetrics:
    sample_count: int
    accuracy: float
    balanced_accuracy: float
    macro_f1: float
    weighted_f1: float
    labels: list[str]
    confusion_matrix: list[list[int]]
    per_class: dict


def calculate_scene_metrics(
    ground_truth: list[str],
    predictions: list[str],
) -> SceneClassificationMetrics:
    if len(ground_truth) != len(predictions):
        raise ValueError("Scene array length mismatch")

    if not ground_truth:
        raise ValueError("Empty scene evaluation data")

    labels = list(SCENE_LABELS)

    if not set(ground_truth).issubset(labels):
        raise ValueError("Invalid reference scene labels")

    if not set(predictions).issubset(labels):
        raise ValueError("Invalid predicted scene labels")

    return SceneClassificationMetrics(
        sample_count=len(ground_truth),
        accuracy=float(accuracy_score(ground_truth, predictions)),
        balanced_accuracy=float(balanced_accuracy_score(ground_truth, predictions)),
        macro_f1=float(
            f1_score(
                ground_truth,
                predictions,
                labels=labels,
                average="macro",
                zero_division=0,
            )
        ),
        weighted_f1=float(
            f1_score(
                ground_truth,
                predictions,
                labels=labels,
                average="weighted",
                zero_division=0,
            )
        ),
        labels=labels,
        confusion_matrix=confusion_matrix(
            ground_truth,
            predictions,
            labels=labels,
        ).tolist(),
        per_class=classification_report(
            ground_truth,
            predictions,
            labels=labels,
            output_dict=True,
            zero_division=0,
        ),
    )
