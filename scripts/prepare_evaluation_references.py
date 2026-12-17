"""Prepare reproducible evaluation reference artifacts."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from visual_asset_intelligence.evaluation.ground_truth import (
    load_ground_truth,
)
from visual_asset_intelligence.evaluation.profiles import (
    build_evaluation_profiles,
)
from visual_asset_intelligence.evaluation.relevance import (
    build_scene_relevance,
)


def calculate_digest(data):
    canonical = json.dumps(
        data,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )

    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def write_json(path, data):
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    path.write_text(
        json.dumps(
            data,
            indent=2,
            allow_nan=False,
        ),
        encoding="utf-8",
    )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--manifest",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--benchmark",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
    )

    args = parser.parse_args()

    dataset = load_ground_truth(args.manifest)

    benchmark = json.loads(args.benchmark.read_text(encoding="utf-8"))

    benchmark_digest = benchmark.pop("benchmark_sha256")

    if calculate_digest(benchmark) != benchmark_digest:
        raise ValueError("Benchmark checksum mismatch")

    if benchmark["benchmark_version"] != "1.0":
        raise ValueError("Unsupported benchmark version")

    if benchmark["manifest_sha256"] != dataset.manifest_sha256:
        raise ValueError("Manifest checksum mismatch")

    queries = benchmark["queries"]

    if len(queries) != benchmark["query_count"]:
        raise ValueError("Query count mismatch")

    if not queries:
        raise ValueError("Empty benchmark")

    query_ids = [query["query_id"] for query in queries]

    if len(query_ids) != len(set(query_ids)):
        raise ValueError("Duplicate query IDs")

    judgments = {}
    statistics = []

    for query in queries:
        query_id = query["query_id"]
        modality = query["modality"]
        asset_id = query["asset_id"]
        target_scene = query["target_scene"]
        query_text = query["query_text"]

        if modality not in {
            "visual",
            "text",
            "hybrid",
        }:
            raise ValueError("Invalid query modality")

        if query["reference_type"] != "scene_proxy":
            raise ValueError("Invalid reference type")

        if modality in {"visual", "hybrid"}:
            if asset_id not in dataset.records:
                raise ValueError("Unknown query asset")

            record = dataset.records[asset_id]

            if (
                record.scene_label != target_scene
                or record.scene_label_source != "cadb_match"
            ):
                raise ValueError("Query scene mismatch")

            if query["exclude_self"] is not True:
                raise ValueError("Query self-exclusion required")

        elif asset_id is not None:
            raise ValueError("Unexpected text query asset")

        if modality in {"text", "hybrid"}:
            if not isinstance(query_text, str) or not query_text.strip():
                raise ValueError("Missing query text")

        elif query_text is not None:
            raise ValueError("Unexpected visual query text")

        result = build_scene_relevance(
            dataset=dataset,
            target_scene=target_scene,
            query_asset_id=asset_id,
            exclude_self=query["exclude_self"],
        )

        if result.relevant_count == 0:
            raise ValueError(f"No relevant assets: {query_id}")

        judgments[query_id] = {
            "target_scene": target_scene,
            "modality": modality,
            "eligible_count": result.eligible_count,
            "relevant_count": result.relevant_count,
            "excluded_unknown_count": (result.excluded_unknown_count),
            "excluded_query_count": (result.excluded_query_count),
            "relevance": result.relevance,
        }

        statistics.append(
            {
                "query_id": query_id,
                "modality": modality,
                "target_scene": target_scene,
                "eligible_count": result.eligible_count,
                "relevant_count": result.relevant_count,
            }
        )

    relevance_report = {
        "version": "1.0",
        "reference_type": "scene_proxy",
        "manifest_sha256": dataset.manifest_sha256,
        "benchmark_sha256": benchmark_digest,
        "query_count": len(queries),
        "judgments": judgments,
    }

    relevance_report["relevance_sha256"] = calculate_digest(relevance_report)

    profiles = build_evaluation_profiles()

    profile_report = {
        "version": "1.0",
        "profile_type": "synthetic",
        "profile_count": len(profiles),
        "profiles": {
            profile_id: profile.model_dump(mode="json")
            for profile_id, profile in profiles.items()
        },
    }

    profile_report["profiles_sha256"] = calculate_digest(profile_report)

    summary = {
        "query_count": len(queries),
        "modality_counts": dict(Counter(query["modality"] for query in queries)),
        "scene_counts": dict(Counter(query["target_scene"] for query in queries)),
        "profile_count": len(profiles),
        "minimum_relevant_count": min(row["relevant_count"] for row in statistics),
        "maximum_relevant_count": max(row["relevant_count"] for row in statistics),
        "query_statistics": statistics,
    }

    write_json(
        args.output_dir / "scene_relevance.json",
        relevance_report,
    )

    write_json(
        args.output_dir / "preference_profiles.json",
        profile_report,
    )

    write_json(
        args.output_dir / "reference_summary.json",
        summary,
    )

    print("Validated queries:", len(queries))
    print("Modality counts:", summary["modality_counts"])
    print("Scene counts:", summary["scene_counts"])
    print("Synthetic profiles:", len(profiles))
    print(
        "Minimum relevant assets:",
        summary["minimum_relevant_count"],
    )
    print(
        "Maximum relevant assets:",
        summary["maximum_relevant_count"],
    )
    print(
        "Relevance SHA256:",
        relevance_report["relevance_sha256"],
    )
    print(
        "Profiles SHA256:",
        profile_report["profiles_sha256"],
    )
    print("Output:", args.output_dir)
    print("EVALUATION REFERENCES PREPARED")


if __name__ == "__main__":
    main()
