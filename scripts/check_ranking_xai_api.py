"""Compare live ranking XAI HTTP results with the existing pure functions."""

import argparse
import copy
import hashlib
import json
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from visual_asset_intelligence.schemas.recommendation import RecommendationResponse
from visual_asset_intelligence.xai.counterfactual import (
    Goal,
    Scenario,
    find_counterfactual,
    simulate,
)
from visual_asset_intelligence.xai.ranking import audit_response
from visual_asset_intelligence.xai.shapley import explain_shap


def call(base_url, route, payload=None):
    body = None if payload is None else json.dumps(payload, allow_nan=False).encode()
    request = Request(
        f"{base_url.rstrip('/')}/xai/{route}",
        data=body,
        headers={"Content-Type": "application/json"} if body is not None else {},
    )
    try:
        with urlopen(request, timeout=60) as response:
            return response.status, json.load(response), response.headers
    except HTTPError as exc:
        return exc.code, json.load(exc), exc.headers


def require(condition, label):
    if not condition:
        raise RuntimeError(f"Validation failed: {label}")


def run(args):
    status, config, _ = call(args.base_url, "config")
    require(status == 200 and config["ranking_available"], "XAI configuration")
    require(config["max_candidates"] == 100, "candidate limit")
    records = []
    for path in args.input:
        evidence = RecommendationResponse.model_validate_json(
            path.read_text(encoding="utf-8-sig")
        )
        require(evidence.count >= 2, "at least two returned candidates")
        data = evidence.model_dump(mode="json")
        encoded = json.dumps(
            data,
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
        digest = hashlib.sha256(encoded).hexdigest()
        weights = evidence.requested_weights.model_dump()
        weights["retrieval"], weights["aesthetic"] = (
            weights["aesthetic"],
            weights["retrieval"],
        )
        scenario = Scenario(weights=weights)
        goal = Goal(asset_rank=2, desired_rank=1)
        references = list(range(2, min(evidence.count, 21) + 1))
        cases = (
            (
                "attribution",
                {"compare_ranks": [1, 2]},
                audit_response(evidence, compare_ranks=(1, 2)),
            ),
            (
                "shap",
                {"target_rank": 1, "reference_ranks": references},
                explain_shap(evidence, target_rank=1, reference_ranks=references),
            ),
            (
                "what-if",
                {"scenario": scenario.model_dump(exclude_unset=True)},
                simulate(evidence, scenario),
            ),
            (
                "counterfactual",
                {"goal": goal.model_dump()},
                find_counterfactual(evidence, goal),
            ),
        )
        for route, fields, expected in cases:
            status, body, headers = call(
                args.base_url, f"ranking/{route}", {"recommendation": data, **fields}
            )
            require(status == 200, f"{path.name}: {route} HTTP status")
            require(headers.get("Cache-Control") == "no-store", "no-store")
            require(body["evidence_sha256"] == digest, "evidence identity")
            require(body["evidence_authenticated"] is False, "evidence trust contract")
            require(body["result"] == json.loads(json.dumps(expected)), route)
            print(f"PASS: {path.name} — {route}")
            records.append({"input": path.name, "operation": route, "status": "passed"})

        tampered = copy.deepcopy(data)
        original = tampered["results"][0]["recommendation_score"]
        tampered["results"][0]["recommendation_score"] = 0.0 if original else 1.0
        for label, payload in (
            ("tampered score", {"recommendation": tampered}),
            ("duplicate ranks", {"recommendation": data, "compare_ranks": [1, 1]}),
            ("client path", {"recommendation": data, "path": "unused.json"}),
        ):
            code, _, _ = call(args.base_url, "ranking/attribution", payload)
            require(code == 422, label)
            print(f"PASS: {path.name} — rejected {label}")
            records.append({"input": path.name, "control": label, "status": "passed"})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps({"status": "passed", "records": records}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Report: {args.output}")
    print("RANKING XAI API VALIDATION PASSED")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, nargs="+", required=True)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
