"""Compare uploaded-image hybrid retrieval experiments."""

import json
from pathlib import Path


def main() -> None:

    experiments = [
        "visual_only",
        "balanced",
        "visual_dominant",
        "semantic_dominant",
        "filtered",
        "no_matches",
        "unseen",
    ]

    header = (
        f"{'Experiment':<20}"
        f"{'Candidates':>12}"
        f"{'Returned':>10}"
        f"{'Top1':>14}"
        f"{'Image ms':>12}"
        f"{'Text ms':>12}"
        f"{'Total ms':>12}"
    )

    print(header)
    print("-" * len(header))

    for experiment in experiments:
        path = Path(f"outputs/uploaded_{experiment}.json")

        if not path.exists():
            print(f"{experiment}: file not found")
            continue

        data = json.loads(
            path.read_text(
                encoding="utf-8-sig",
            )
        )

        top1 = data["results"][0]["filename"] if data["results"] else "-"

        print(
            f"{experiment:<20}"
            f"{data['unique_candidates']:>12}"
            f"{data['count']:>10}"
            f"{top1:>14}"
            f"{data['image_encoding_latency_ms']:>12.2f}"
            f"{data['semantic_latency_ms']:>12.2f}"
            f"{data['total_latency_ms']:>12.2f}"
        )


if __name__ == "__main__":
    main()
