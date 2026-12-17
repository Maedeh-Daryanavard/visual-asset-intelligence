"""Exercise the local read-only metadata API against a verified evaluation manifest."""

import argparse
import json
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from visual_asset_intelligence.datasets.manifest import verify_manifest
from visual_asset_intelligence.generation.smolvlm import (
    MODEL_500_ID,
    MODEL_500_REVISION,
)


def request(base_url: str, path: str, *, expected: int = 200, method="GET"):
    req = Request(base_url.rstrip("/") + path, method=method)
    try:
        with urlopen(req, timeout=30) as response:
            status = response.status
            payload = json.loads(response.read())
    except HTTPError as exc:
        status = exc.code
        payload = json.loads(exc.read())
    assert status == expected, (path, status, payload)
    return payload


def run(args):
    manifest = verify_manifest(args.manifest, Path.cwd())
    assert manifest["split"] == "test"
    expected_assets = {sample["asset_id"] for sample in manifest["samples"]}
    base = args.base_url
    model_query = {"model_name": MODEL_500_ID, "review_status": "unreviewed"}
    result = []
    for offset in range(0, args.expected_count, 5):
        query = urlencode({**model_query, "limit": 5, "offset": offset})
        page = request(base, "/visual-metadata?" + query)
        assert page["total"] == args.expected_count, page["total"]
        assert page["count"] == len(page["predictions"])
        assert page["offset"] == offset
        assert page["limit"] == 5
        result.extend(page["predictions"])
    assert len(result) == args.expected_count
    ids = {row["asset_id"] for row in result}
    assert len(ids) == args.expected_count and ids <= expected_assets
    order = [(row["asset_id"], row["prediction_id"]) for row in result]
    assert order == sorted(order)
    for row in result:
        assert row["evidence_kind"] == "generated_observation"
        assert row["model_name"] == MODEL_500_ID
        assert row["model_revision"] == MODEL_500_REVISION
        assert row["review_status"] == "unreviewed"
        assert "raw_evidence" not in row and "file_path" not in row
    print(f"PASS: Stable filtered pagination ({len(result)} predictions)")

    first = result[0]
    path = f"/visual-metadata/assets/{first['asset_id']}?" + urlencode(model_query)
    page = request(base, path)
    assert page["total"] == page["count"] == 1
    assert page["predictions"][0] == first
    print("PASS: Asset-specific generated evidence")

    path = f"/visual-metadata/records/{first['prediction_id']}"
    detail = request(base, path)
    assert all(detail[key] == value for key, value in first.items())
    assert detail["raw_evidence"]["asset_id"] == first["asset_id"]
    assert detail["raw_evidence"]["caption"] == first["caption"]
    assert detail["source_context"]["manifest_sha256"] == manifest["manifest_sha256"]
    assert "file_path" not in detail["source_context"]
    print("PASS: Raw evidence and bounded provenance")

    if expected_assets - ids:
        empty_id = min(expected_assets - ids)
        empty = request(
            base, f"/visual-metadata/assets/{empty_id}?" + urlencode(model_query)
        )
        assert empty["total"] == empty["count"] == 0
        assert empty["predictions"] == []
        print("PASS: Existing image without matching metadata")

    unknown = "0" * 64
    assert unknown not in expected_assets
    request(base, f"/visual-metadata/assets/{unknown}", expected=404)
    request(base, "/visual-metadata/assets/not-an-id", expected=422)
    request(base, "/visual-metadata?limit=101", expected=422)
    request(base, "/visual-metadata?review_status=verified", expected=422)
    request(base, "/visual-metadata/records/0", expected=422)
    request(base, "/visual-metadata", expected=405, method="POST")
    print("PASS: Missing asset, bounded inputs and read-only route")
    print("VISUAL METADATA API VALIDATION PASSED")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--expected-count", type=int, required=True)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    args = parser.parse_args()
    if args.expected_count <= 0:
        parser.error("Expected count must be positive.")
    run(args)


if __name__ == "__main__":
    main()
