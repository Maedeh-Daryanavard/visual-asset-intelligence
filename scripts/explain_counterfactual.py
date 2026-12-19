"""Simulate ranking what-if scenarios and bounded counterfactual goals."""

import argparse
import hashlib
import json
from pathlib import Path

from scripts.explain_recommendation import MAX_INPUT_BYTES, _unique_keys
from visual_asset_intelligence.schemas.recommendation import RecommendationResponse
from visual_asset_intelligence.xai.counterfactual import (
    Goal,
    Scenario,
    find_counterfactual,
    simulate,
)

MAX_SCENARIO_BYTES = 64 * 1024


def _read(path, limit):
    with path.open("rb") as stream:
        raw = stream.read(limit + 1)
    if len(raw) > limit:
        raise ValueError(f"Input exceeds size limit: {path.name}")
    decoded = raw.decode("utf-8-sig")
    json.loads(decoded, object_pairs_hook=_unique_keys)
    return raw, decoded


def explain_file(
    input_path: Path,
    output_path: Path,
    *,
    scenario_path: Path | None = None,
    goal: Goal | None = None,
):
    for source in (input_path, scenario_path):
        if source is not None and (
            source.resolve() == output_path.resolve()
            or (output_path.exists() and source.samefile(output_path))
        ):
            raise ValueError("Refusing to overwrite source evidence.")
    raw, decoded = _read(input_path, MAX_INPUT_BYTES)
    response = RecommendationResponse.model_validate_json(decoded, strict=True)
    scenario = Scenario()
    scenario_hash = None
    if scenario_path is not None:
        scenario_raw, scenario_json = _read(scenario_path, MAX_SCENARIO_BYTES)
        scenario = Scenario.model_validate_json(scenario_json, strict=True)
        scenario_hash = hashlib.sha256(scenario_raw).hexdigest()
    report = {
        "schema_version": 1,
        "source_sha256": hashlib.sha256(raw).hexdigest(),
        "scenario_sha256": scenario_hash,
        "what_if": simulate(response, scenario),
        "goal": find_counterfactual(response, goal) if goal is not None else None,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scenario", type=Path)
    parser.add_argument("--asset-rank", type=int)
    parser.add_argument("--desired-rank", type=int)
    parser.add_argument("--feature", default="aesthetic")
    args = parser.parse_args()
    if (args.asset_rank is None) != (args.desired_rank is None):
        parser.error("Provide --asset-rank and --desired-rank together.")
    if args.asset_rank is None and args.feature != "aesthetic":
        parser.error("--feature requires a counterfactual rank goal.")
    goal = (
        Goal(
            asset_rank=args.asset_rank,
            desired_rank=args.desired_rank,
            feature=args.feature,
        )
        if args.asset_rank is not None
        else None
    )
    report = explain_file(
        args.input, args.output, scenario_path=args.scenario, goal=goal
    )
    result = report["what_if"]
    print(
        f"Replayed candidates: {result['simulated_candidate_count']}"
        f"/{result['original_candidate_count']} (recorded set only)"
    )
    print("Baseline maximum residual:", result["baseline_max_score_residual"])
    print("What-if ranking:")
    for row in result["results"]:
        if row["excluded"]:
            print(
                f"  #{row['original_rank']} -> excluded: "
                f"{row['filename']} ({row['decision_reason']})"
            )
        else:
            print(
                f"  #{row['original_rank']} -> #{row['rank']}: {row['filename']} "
                f"{row['original_score']:.6f} -> {row['score']:.6f} "
                f"(delta={row['score_delta']:+.6f})"
            )
    if report["goal"] is not None:
        result = report["goal"]
        print("Counterfactual under original settings:", result["status"])
        print("Feature:", result["goal"]["feature"])
        print("Initial normalized feature:", result["initial_feature_value"])
        print("Hypothetical normalized feature:", result["hypothetical_feature_value"])
        print("Normalized change:", result["normalized_change"])
        print("Best endpoint rank:", result["endpoint_rank"])
        if result["counterfactual"] is not None:
            print("Counterfactual rank:", result["counterfactual"]["rank"])
            print("Counterfactual score:", result["counterfactual"]["score"])
        print("Previous grid point:", result["previous_grid_point"])
    print("Report:", args.output)
    print("COUNTERFACTUAL ANALYSIS COMPLETED (conditional recorded candidate set)")


if __name__ == "__main__":
    main()
