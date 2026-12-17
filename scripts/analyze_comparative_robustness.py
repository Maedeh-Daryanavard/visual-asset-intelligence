"""Analyze the stored comparative report without running any models."""

import argparse
import hashlib
import json
from pathlib import Path

from visual_asset_intelligence.evaluation.robustness import analyze_robustness


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resamples", type=int, default=2000)
    args = parser.parse_args()
    raw = args.input.read_bytes()
    source = json.loads(raw)
    report = analyze_robustness(source, seed=args.seed, resamples=args.resamples)
    report["source_sha256"] = hashlib.sha256(raw).hexdigest()
    report["provenance"] = source["provenance"]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, allow_nan=False), encoding="utf-8"
    )

    print("Paired queries:", report["paired_query_count"])
    print("Validated paired rows:", report["validated_metric_rows"])
    print("\nPAIRED EFFECTS @5 (exploratory 95% scene-cluster intervals)")
    for row in report["contrasts"]:
        if row["k"] != 5:
            continue
        if row["profile"]:
            if (
                row["control"] != "M6-no-preference"
                or row["metric"] != "preference_match"
            ):
                continue
        stats = row["all_scenes"]
        lo, hi = stats["scene_macro_ci95"]
        sensitivity = row["without_other_queries"]["mean_delta"]
        print(
            f"{row['method']} vs {row['control']} {row['profile']} "
            f"{row['metric']}: delta={stats['mean_delta']:+.4f} "
            f"CI=[{lo:+.4f}, {hi:+.4f}] "
            f"without_other={sensitivity:+.4f}"
        )

    print("\nOPPOSITE PROFILES @5")
    for row in report["opposite_profile_effects"]:
        if row["k"] == 5:
            stats = row["all_scenes"]
            lo, hi = stats["scene_macro_ci95"]
            print(
                f"{row['attribute_group']}: delta={stats['mean_delta']:+.4f} "
                f"CI=[{lo:+.4f}, {hi:+.4f}] "
                f"positive={stats['positive_count']}/{stats['query_count']} "
                f"ties={stats['tie_count']}"
            )
    print("Report:", args.output)
    print("ROBUSTNESS ANALYSIS COMPLETED")


if __name__ == "__main__":
    main()
