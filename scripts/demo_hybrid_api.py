"""Client demonstration for the hybrid retrieval REST API."""

import argparse
import json
import mimetypes
import time
from pathlib import Path

import requests


def main() -> None:

    parser = argparse.ArgumentParser(
        description="Demonstrate uploaded hybrid retrieval API."
    )

    parser.add_argument(
        "--image",
        type=Path,
        required=True,
    )

    parser.add_argument("--query", default=None)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--candidate-k", type=int, default=20)
    parser.add_argument("--visual-weight", type=float, default=0.5)
    parser.add_argument("--semantic-weight", type=float, default=0.5)
    parser.add_argument("--rrf-k", type=int, default=60)
    parser.add_argument("--include-self", action="store_true")
    parser.add_argument("--filters", default=None)
    parser.add_argument("--repeat", type=int, default=1)

    parser.add_argument(
        "--api-url",
        default="http://127.0.0.1:8000",
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=None,
    )

    args = parser.parse_args()

    if not args.image.is_file():
        parser.error(f"Image not found: {args.image}")

    if args.repeat < 1:
        parser.error("--repeat must be positive.")

    url = args.api_url.rstrip("/") + "/retrieval/search-hybrid-by-image"

    form_data = {
        "top_k": str(args.top_k),
        "candidate_k": str(args.candidate_k),
        "visual_weight": str(args.visual_weight),
        "semantic_weight": str(args.semantic_weight),
        "rrf_k": str(args.rrf_k),
        "exclude_self": str(not args.include_self).lower(),
    }

    if args.query is not None:
        form_data["query"] = args.query

    if args.filters is not None:
        try:
            filters = json.loads(args.filters)
        except json.JSONDecodeError as exc:
            parser.error(f"Invalid filter JSON: {exc}")

        if not isinstance(filters, dict):
            parser.error("Filters must be a JSON object.")

        form_data["filters"] = json.dumps(filters)

    content_type = (
        mimetypes.guess_type(args.image.name)[0] or "application/octet-stream"
    )

    results = []

    with requests.Session() as session:
        for index in range(args.repeat):
            start = time.perf_counter()

            with args.image.open("rb") as image_file:
                response = session.post(
                    url,
                    files={
                        "file": (
                            args.image.name,
                            image_file,
                            content_type,
                        )
                    },
                    data=form_data,
                    timeout=180,
                )

            latency_ms = (time.perf_counter() - start) * 1000

            if not response.ok:
                parser.exit(
                    1,
                    f"HTTP {response.status_code}: {response.text}\n",
                )

            result = response.json()

            results.append(
                {
                    "iteration": index + 1,
                    "http_latency_ms": latency_ms,
                    "response": result,
                }
            )

            print(
                f"Request {index + 1}: "
                f"HTTP={latency_ms:.2f} ms | "
                f"Service={result['total_latency_ms']:.2f} ms | "
                f"Results={result['count']}"
            )

    print(json.dumps(results[-1]["response"], indent=2))

    if args.output is not None:
        args.output.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        args.output.write_text(
            json.dumps(results, indent=2),
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
