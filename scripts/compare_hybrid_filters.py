"""Compare structured hybrid retrieval experiments."""

import json
from pathlib import Path


def main() -> None:
    experiments = [
        "positive_filter",
        "negative_filter",
        "square",
        "valid_combined",
        "partial_filter",
    ]

    header = (
        f"{'Experiment':<20}"
        f"{'Eligible':>10}"
        f"{'Candidates':>12}"
        f"{'Returned':>10}"
        f"{'SQL ms':>12}"
        f"{'Total ms':>12}"
    )

    print(header)
    print("-" * len(header))

    for experiment in experiments:
        path = Path(f"outputs/hybrid_{experiment}.json")

        if not path.exists():
            print(f"{experiment}: file not found")
            continue

        data = json.loads(path.read_text(encoding="utf-8-sig"))

        eligible = data.get("eligible_assets")
        candidates = data["unique_candidates"]
        returned = data["count"]
        sql_ms = data.get("filter_latency_ms")
        total_ms = data["total_latency_ms"]

        eligible_text = str(eligible) if eligible is not None else "N/A"

        sql_text = f"{sql_ms:.3f}" if sql_ms is not None else "N/A"

        print(
            f"{experiment:<20}"
            f"{eligible_text:>10}"
            f"{candidates:>12}"
            f"{returned:>10}"
            f"{sql_text:>12}"
            f"{total_ms:>12.2f}"
        )


if __name__ == "__main__":
    main()
