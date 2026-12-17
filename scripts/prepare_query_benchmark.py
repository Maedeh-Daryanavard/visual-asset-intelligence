"""Generate reproducible scene-based evaluation queries."""

import argparse
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

from visual_asset_intelligence.evaluation.ground_truth import (
    SCENE_LABELS,
    load_ground_truth,
)

SCENE_QUERIES = {
    "animal": [
        "A photograph of an animal",
        "An animal in its surroundings",
    ],
    "architecture": [
        "A photograph of a building",
        "Architectural structures and design",
    ],
    "cityscape": [
        "An urban city scene",
        "A photograph of city streets or skyline",
    ],
    "human": [
        "A photograph featuring people",
        "A person as the main subject",
    ],
    "indoor": [
        "An indoor environment",
        "A photograph taken inside a room",
    ],
    "landscape": [
        "A natural landscape",
        "An outdoor scenic view",
    ],
    "night": [
        "A nighttime photograph",
        "A scene photographed after dark",
    ],
    "other": [
        "A miscellaneous photographic subject",
        "An unusual or uncategorized scene",
    ],
    "plant": [
        "A photograph of plants",
        "Flowers, leaves or vegetation",
    ],
    "static": [
        "A still-life photograph",
        "An arrangement of inanimate objects",
    ],
}


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--manifest",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--output",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    args = parser.parse_args()

    dataset = load_ground_truth(args.manifest)

    groups = defaultdict(list)

    for record in dataset.records.values():
        if record.scene_label is not None and record.scene_label_source == "cadb_match":
            groups[record.scene_label].append(record)

    rng = random.Random(args.seed)
    queries = []

    for scene in SCENE_LABELS:
        records = sorted(
            groups[scene],
            key=lambda record: record.asset_id,
        )

        if len(records) < 3:
            raise ValueError(f"Insufficient reference images: {scene}")

        selected = rng.sample(records, 3)

        for index, record in enumerate(selected, start=1):
            queries.append(
                {
                    "query_id": f"visual-{scene}-{index:02d}",
                    "modality": "visual",
                    "asset_id": record.asset_id,
                    "query_text": None,
                    "target_scene": scene,
                    "exclude_self": True,
                    "reference_type": "scene_proxy",
                }
            )

        for index, query in enumerate(
            SCENE_QUERIES[scene],
            start=1,
        ):
            queries.append(
                {
                    "query_id": f"text-{scene}-{index:02d}",
                    "modality": "text",
                    "asset_id": None,
                    "query_text": query,
                    "target_scene": scene,
                    "exclude_self": False,
                    "reference_type": "scene_proxy",
                }
            )

        for index, record in enumerate(selected, start=1):
            queries.append(
                {
                    "query_id": f"hybrid-{scene}-{index:02d}",
                    "modality": "hybrid",
                    "asset_id": record.asset_id,
                    "query_text": SCENE_QUERIES[scene][(index - 1) % 2],
                    "target_scene": scene,
                    "exclude_self": True,
                    "reference_type": "scene_proxy",
                }
            )

    benchmark = {
        "benchmark_version": "1.0",
        "dataset": "AADB",
        "manifest_sha256": dataset.manifest_sha256,
        "seed": args.seed,
        "query_count": len(queries),
        "queries": queries,
    }

    canonical = json.dumps(
        benchmark,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )

    benchmark["benchmark_sha256"] = hashlib.sha256(
        canonical.encode("utf-8")
    ).hexdigest()

    args.output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    args.output.write_text(
        json.dumps(
            benchmark,
            indent=2,
            allow_nan=False,
        ),
        encoding="utf-8",
    )

    print("Visual queries:", 30)
    print("Text queries:", 20)
    print("Hybrid queries:", 30)
    print("Total queries:", len(queries))
    print("Benchmark SHA256:", benchmark["benchmark_sha256"])
    print("Output:", args.output)
    print("QUERY BENCHMARK CREATED")


if __name__ == "__main__":
    main()
