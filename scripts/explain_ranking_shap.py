"""Explain a recorded ranking score using empirical reference-relative SHAP."""

import argparse
import hashlib
import json
from pathlib import Path

from scripts.explain_recommendation import MAX_INPUT_BYTES, _unique_keys
from visual_asset_intelligence.schemas.recommendation import RecommendationResponse
from visual_asset_intelligence.xai.shapley import explain_shap


def explain_file(
    input_path: Path,
    output_path: Path,
    *,
    target_rank: int,
    reference_ranks: list[int],
) -> dict:
    if input_path.resolve() == output_path.resolve() or (
        output_path.exists() and input_path.samefile(output_path)
    ):
        raise ValueError("Refusing to overwrite source recommendation evidence.")
    with input_path.open("rb") as stream:
        raw = stream.read(MAX_INPUT_BYTES + 1)
    if len(raw) > MAX_INPUT_BYTES:
        raise ValueError("Recommendation response exceeds input size limit.")
    decoded = raw.decode("utf-8-sig")
    json.loads(decoded, object_pairs_hook=_unique_keys)
    response = RecommendationResponse.model_validate_json(decoded, strict=True)
    report = explain_shap(
        response, target_rank=target_rank, reference_ranks=reference_ranks
    )
    report["source_sha256"] = hashlib.sha256(raw).hexdigest()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--target-rank", type=int, required=True)
    parser.add_argument("--reference-ranks", type=int, nargs="+", required=True)
    args = parser.parse_args()
    report = explain_file(
        args.input,
        args.output,
        target_rank=args.target_rank,
        reference_ranks=args.reference_ranks,
    )
    print("Target:", report["target"]["filename"])
    print("Reference ranks:", [row["rank"] for row in report["references"]])
    print(f"Reference baseline: {report['baseline_score']:.8f}")
    print(f"Target score: {report['target']['score']:.8f}")
    print(f"Score delta: {report['score_delta']:+.8f}")
    print("Criterion SHAP values:")
    for row in report["criteria"]:
        print(f"  {row['feature']}: {row['shap_value']:+.8f}")
    if report["preference"] is not None:
        print("Preference SHAP decomposition (not additional score):")
        for row in report["preference"]["attributes"]:
            print(f"  {row['feature']}: {row['shap_value']:+.8f}")
        print("Preference residual:", report["preference"]["residual"])
    print("Completeness residual:", report["residual"])
    print("Report:", args.output)
    print("RANKING SHAP AUDIT PASSED")


if __name__ == "__main__":
    main()
