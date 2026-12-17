"""Reference scene relevance for retrieval evaluation."""

from dataclasses import dataclass

from visual_asset_intelligence.evaluation.ground_truth import (
    SCENE_LABELS,
    GroundTruthDataset,
)


@dataclass(frozen=True)
class SceneRelevance:
    target_scene: str
    eligible_asset_ids: tuple[str, ...]
    relevance: dict[str, float]
    relevant_count: int
    eligible_count: int
    excluded_unknown_count: int
    excluded_query_count: int


def build_scene_relevance(
    dataset: GroundTruthDataset,
    target_scene: str,
    query_asset_id: str | None = None,
    exclude_self: bool = True,
) -> SceneRelevance:
    if target_scene not in SCENE_LABELS:
        raise ValueError("Invalid target scene")

    if query_asset_id is not None and query_asset_id not in dataset.records:
        raise ValueError("Unknown query asset")

    relevance = {}
    excluded_unknown = 0
    excluded_query = 0

    for asset_id, record in sorted(dataset.records.items()):
        if record.scene_label is None or record.scene_label_source != "cadb_match":
            excluded_unknown += 1
            continue

        if exclude_self and asset_id == query_asset_id:
            excluded_query += 1
            continue

        relevance[asset_id] = float(record.scene_label == target_scene)

    relevant_count = sum(grade == 1.0 for grade in relevance.values())

    return SceneRelevance(
        target_scene=target_scene,
        eligible_asset_ids=tuple(relevance),
        relevance=relevance,
        relevant_count=relevant_count,
        eligible_count=len(relevance),
        excluded_unknown_count=excluded_unknown,
        excluded_query_count=excluded_query,
    )
