"""Summarize hybrid ranking sensitivity experiments."""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input",
        type=Path,
        default=Path("outputs/hybrid_ranking_evaluation.json"),
    )

    args = parser.parse_args()

    report = json.loads(args.input.read_text(encoding="utf-8"))

    for source, experiments in report["experiments"].items():
        print("\n" + "=" * 85)
        print(f"QUERY SOURCE: {source.upper()}")
        print("=" * 85)

        print("\nWEIGHT SENSITIVITY")

        print(
            f"{'Visual':>8}"
            f"{'Semantic':>10}"
            f"{'Top-1':>15}"
            f"{'Jaccard-V':>12}"
            f"{'Jaccard-S':>12}"
            f"{'Jaccard-B':>12}"
        )

        for item in experiments["weight_sensitivity"]:
            comparisons = item["comparisons"]

            visual = comparisons["visual_only"]["jaccard_similarity"]

            semantic = comparisons["semantic_only"]["jaccard_similarity"]

            balanced = comparisons["balanced"]["jaccard_similarity"]

            print(
                f"{item['visual_weight']:>8.1f}"
                f"{item['semantic_weight']:>10.1f}"
                f"{str(item['top_1']):>15}"
                f"{visual:>12.3f}"
                f"{semantic:>12.3f}"
                f"{balanced:>12.3f}"
            )

        for key, title in [
            (
                "candidate_sensitivity",
                "CANDIDATE SENSITIVITY",
            ),
            (
                "rrf_sensitivity",
                "RRF SENSITIVITY",
            ),
        ]:
            print(f"\n{title}")

            print(
                f"{'Experiment':<25}"
                f"{'Top-1':>15}"
                f"{'Candidates':>12}"
                f"{'Overlap':>10}"
                f"{'Jaccard':>10}"
                f"{'Rank shift':>12}"
            )

            for item in experiments[key]:
                comparison = item["comparison_to_balanced"]

                displacement = comparison["mean_rank_displacement"]

                displacement_text = (
                    f"{displacement:.2f}" if displacement is not None else "N/A"
                )

                print(
                    f"{item['experiment']:<25}"
                    f"{str(item['top_1']):>15}"
                    f"{item['unique_candidates']:>12}"
                    f"{comparison['top_k_overlap']:>10}"
                    f"{comparison['jaccard_similarity']:>10.3f}"
                    f"{displacement_text:>12}"
                )


if __name__ == "__main__":
    main()
