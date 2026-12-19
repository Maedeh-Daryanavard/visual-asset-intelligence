"""Evaluate recorded attribution, reference-based SHAP and counterfactuals."""

import argparse
import hashlib
import json
import platform
from pathlib import Path

from scripts.explain_counterfactual import _read
from scripts.explain_recommendation import MAX_INPUT_BYTES
from visual_asset_intelligence.schemas.recommendation import RecommendationResponse
from visual_asset_intelligence.xai.evaluation import evaluate_ranking


def run(inputs, output):
    if len(set(path.resolve() for path in inputs)) != len(inputs):
        raise ValueError("Choose distinct recommendation inputs.")
    for path in inputs:
        if path.resolve() == output.resolve() or (
            output.exists() and path.samefile(output)
        ):
            raise ValueError("Refusing to overwrite source evidence.")
    reports = []
    for path in inputs:
        raw, decoded = _read(path, MAX_INPUT_BYTES)
        response = RecommendationResponse.model_validate_json(decoded, strict=True)
        report = evaluate_ranking(response)
        report.update(source=path.name, source_sha256=hashlib.sha256(raw).hexdigest())
        reports.append(report)
        print(path.name, flush=True)
        print(json.dumps(report["summary"], indent=2), flush=True)
        print(f"Elapsed: {report['elapsed_seconds']:.3f}s", flush=True)
    result = {
        "schema_version": 1,
        "status": "passed",
        "python": platform.python_version(),
        "cases": reports,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print("Report:", output)
    print("RANKING XAI NUMERICAL EVALUATION PASSED")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.input, args.output)


if __name__ == "__main__":
    main()
