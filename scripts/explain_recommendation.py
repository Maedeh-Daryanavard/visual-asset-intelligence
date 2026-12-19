"""Audit a recorded recommendation response without retrieval or model inference."""

import argparse
import hashlib
import json
from pathlib import Path

from visual_asset_intelligence.schemas.recommendation import RecommendationResponse
from visual_asset_intelligence.xai.ranking import audit_response

MAX_INPUT_BYTES = 4 * 1024 * 1024


def _unique_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def explain_file(
    input_path: Path,
    output_path: Path,
    compare_ranks: tuple[int, int] | None = None,
) -> dict:
    """Validate the source and write an independent, indexed-by-rank report."""
    if input_path.resolve() == output_path.resolve():
        raise ValueError("Refusing to overwrite source recommendation evidence.")
    if output_path.exists() and input_path.samefile(output_path):
        raise ValueError("Refusing to overwrite source recommendation evidence.")
    with input_path.open("rb") as stream:
        raw = stream.read(MAX_INPUT_BYTES + 1)
    if len(raw) > MAX_INPUT_BYTES:
        raise ValueError("Recommendation response exceeds input size limit.")
    decoded = raw.decode("utf-8-sig")
    # Reject ambiguous JSON before schema validation. Preserve the hash of
    # the exact bytes provided by the caller, including any BOM.
    json.loads(decoded, object_pairs_hook=_unique_keys)
    response = RecommendationResponse.model_validate_json(decoded, strict=True)
    report = audit_response(response, compare_ranks=compare_ranks)
    report["source_sha256"] = hashlib.sha256(raw).hexdigest()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--compare-ranks", type=int, nargs=2)
    args = parser.parse_args()
    pair = tuple(args.compare_ranks) if args.compare_ranks is not None else None
    report = explain_file(args.input, args.output, pair)
    print("Audited returned recommendations:", report["audited_results"])
    print("Maximum score residual:", report["max_absolute_score_residual"])
    for asset in report["assets"]:
        print(f"#{asset['rank']} {asset['filename']}: {asset['score']:.6f}")
    comparison = report["comparison"]
    if comparison is not None:
        print(
            f"Score difference #{comparison['first_rank']} - "
            f"#{comparison['second_rank']}: {comparison['score_delta']:+.6f}"
        )
        for row in comparison["criterion_deltas"]:
            print(f"  {row['criterion']}: {row['delta']:+.6f}")
        print("Ordering basis:", comparison["ordering_basis"])
    print("Report:", args.output)
    print("RANKING ATTRIBUTION AUDIT PASSED")


if __name__ == "__main__":
    main()
