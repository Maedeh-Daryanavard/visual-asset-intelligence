"""Demonstrate explanations using stored recommendation results."""

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter

from visual_asset_intelligence.recommendation.explanations import (
    explain_exclusion,
    explain_ranking,
)
from visual_asset_intelligence.recommendation.policy_ranking import (
    rerank_with_policy,
)
from visual_asset_intelligence.recommendation.reranking import (
    RankingCandidate,
)
from visual_asset_intelligence.schemas.recommendation import (
    RecommendationWeights,
)


def load_candidates(path):
    report = json.loads(path.read_text(encoding="utf-8"))

    scenario = next(
        item for item in report["scenarios"] if item["name"] == "context_aware_exact"
    )

    candidates = [
        RankingCandidate(
            asset_id=item["asset_id"],
            filename=item["filename"],
            retrieval_rank=item["retrieval_rank"],
            fusion_score=item["retrieval_score"] / 61,
            overall_score=item["aesthetic_score"],
            scene_label=item["scene"],
            scene_confidence=item["scene_confidence"],
        )
        for item in scenario["results"]
    ]

    return candidates, scenario["target_scene"]


def simulate_missing(candidates):
    modified = []

    for index, candidate in enumerate(candidates):
        if index == 0:
            candidate = replace(
                candidate,
                overall_score=None,
            )
        elif index == 1:
            candidate = replace(
                candidate,
                scene_label=None,
                scene_confidence=None,
            )
        elif index == 2:
            candidate = replace(
                candidate,
                overall_score=None,
                scene_label=None,
                scene_confidence=None,
            )

        modified.append(candidate)

    return modified


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input",
        type=Path,
        default=Path("outputs/recommendation_reranking_demo.json"),
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/recommendation_explanations.json"),
    )

    args = parser.parse_args()

    candidates, target_scene = load_candidates(args.input)

    modified = simulate_missing(candidates)

    scenarios = [
        ("complete", candidates, "redistribute"),
        ("missing_redistribute", modified, "redistribute"),
        ("missing_exclude", modified, "exclude"),
    ]

    report = {
        "source": str(args.input),
        "target_scene": target_scene,
        "candidate_count": len(candidates),
        "scenarios": [],
    }

    for name, pool, policy in scenarios:
        result = rerank_with_policy(
            pool,
            weights=RecommendationWeights(),
            target_scene=target_scene,
            top_k=5,
            policy=policy,
        )

        start = perf_counter()

        explanations = [
            explain_ranking(
                outcome,
                recommendation_rank=rank,
                target_scene=target_scene,
            )
            for rank, outcome in enumerate(
                result.results,
                start=1,
            )
        ]

        exclusions = [explain_exclusion(outcome) for outcome in result.excluded]

        latency_ms = (perf_counter() - start) * 1000

        print("\n" + "=" * 85)
        print(name.upper())
        print("=" * 85)

        print("Returned:", len(explanations))
        print("Excluded:", len(exclusions))
        print(f"Explanation latency: {latency_ms:.4f} ms")

        for explanation in explanations:
            print("\n" + "-" * 85)

            print(f"Rank {explanation.recommendation_rank}: {explanation.filename}")

            print(f"Final score: {explanation.final_score:.4f}")

            print(
                "Dominant criterion:",
                explanation.dominant_criterion,
            )

            print(
                f"\n{'Criterion':12s} "
                f"{'Score':>10s} "
                f"{'Weight':>10s} "
                f"{'Contribution':>14s} "
                f"{'Share':>10s}"
            )

            for item in explanation.criteria:
                score = f"{item.score:.4f}" if item.score is not None else "N/A"

                print(
                    f"{item.name:12s} "
                    f"{score:>10s} "
                    f"{item.effective_weight:10.4f} "
                    f"{item.contribution:14.4f} "
                    f"{item.contribution_share:9.2%}"
                )

            print("\nExplanation:")
            print(explanation.summary)

        for exclusion in exclusions:
            print("\nExcluded:", exclusion.summary)

        report["scenarios"].append(
            {
                "name": name,
                "policy": policy,
                "explanation_latency_ms": latency_ms,
                "results": [asdict(item) for item in explanations],
                "excluded": [asdict(item) for item in exclusions],
            }
        )

    args.output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    args.output.write_text(
        json.dumps(
            report,
            indent=2,
            allow_nan=False,
        ),
        encoding="utf-8",
    )

    print("\nReport saved:", args.output)
    print("Ranking explanation demonstration: PASSED")


if __name__ == "__main__":
    main()
