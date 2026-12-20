"""Validate one real fixed-scene visual LIME HTTP explanation."""

import argparse
import base64
import hashlib
import json
import math
import shutil
import tempfile
from io import BytesIO
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from PIL import Image

from visual_asset_intelligence.datasets.aadb import ATTRIBUTES
from visual_asset_intelligence.schemas.recommendation import RecommendationResponse
from visual_asset_intelligence.schemas.visual_xai import (
    PARITY_TOLERANCE,
    PREVIEW_EDGE,
    VisualLimeResult,
)
from visual_asset_intelligence.xai.ranking import audit_response

TARGETS = ("overall_score", *ATTRIBUTES)


def require(condition, label):
    if not condition:
        raise RuntimeError(f"Validation failed: {label}")


def call(base_url, route, payload=None):
    data = None if payload is None else json.dumps(payload, allow_nan=False).encode()
    request = Request(
        f"{base_url.rstrip('/')}/{route}",
        data=data,
        headers={"Content-Type": "application/json"} if data is not None else {},
    )
    try:
        with urlopen(request, timeout=300) as response:
            return response.status, json.load(response), response.headers
    except HTTPError as exc:
        return exc.code, json.load(exc), exc.headers


def decode_png(encoded, size):
    data = base64.b64decode(encoded, validate=True)
    with Image.open(BytesIO(data)) as image:
        require(image.format == "PNG" and image.size == size, "PNG preview")
        image.verify()
    return data


def run(args):
    if args.output_dir.exists():
        raise FileExistsError("Choose a new output directory.")
    evidence = RecommendationResponse.model_validate_json(
        args.input.read_text(encoding="utf-8-sig")
    )
    audit = audit_response(evidence)
    require(1 <= args.rank <= evidence.count, "returned rank")
    item = evidence.results[args.rank - 1]
    require(
        item.aesthetic_prediction_available and item.scene_label is not None,
        "stored scene-aware prediction",
    )
    require(item.aesthetic_model_version is not None, "recorded model version")
    base_url = args.base_url
    status, config, _ = call(base_url, "xai/config")
    require(status == 200 and config["visual_lime_available"], "Visual LIME configured")
    status, stats_before, _ = call(base_url, "aesthetics/stats")
    require(status == 200, "initial prediction counts")
    payload = {
        "asset_id": item.asset_id,
        "model_version": item.aesthetic_model_version,
        "segmentation": args.segmentation,
        "regions": args.regions,
        "samples": args.samples,
        "seed": args.seed,
        "baseline": args.baseline,
    }
    for invalid in (
        {**payload, "path": "unused.jpg"},
        {**payload, "samples": 257},
        {**payload, "scene_label": "night"},
    ):
        status, _, _ = call(base_url, "xai/visual/lime", invalid)
        require(status == 422, "invalid visual controls rejected")
    print("PASS: client paths, excessive samples and scene overrides rejected")
    print(f"Explaining rank {args.rank}: {item.filename}", flush=True)
    status, body, headers = call(base_url, "xai/visual/lime", payload)
    require(status == 200, f"visual explanation HTTP {status}: {body.get('detail')}")
    require(headers.get("Cache-Control") == "no-store", "no-store")
    result = VisualLimeResult.model_validate(body)
    require(result.asset_id == item.asset_id, "asset identity")
    require(result.model_name == item.aesthetic_model_name, "model name")
    require(result.model_version == item.aesthetic_model_version, "checkpoint identity")
    require(result.scene_label == item.scene_label, "recorded fixed scene")
    require(result.request.model_dump() == payload, "request echo")
    require(set(result.targets) == set(TARGETS), "all twelve outputs")
    require(result.model_calls == args.samples, "one shared inference matrix")
    require(result.fit_count + result.heldout_count == args.samples, "mask accounting")
    require(result.heldout_count >= 16, "held-out masks")
    expected = {"overall_score": item.overall_aesthetic_score}
    expected.update(
        {
            row["attribute_name"]: row["raw_score"]
            for row in audit["assets"][args.rank - 1]["attributes"]
            if row["raw_score"] is not None
        }
    )
    size = (result.preview_width, result.preview_height)
    require(1 <= min(size) and max(size) <= PREVIEW_EDGE, "bounded preview")
    images = {
        "original.png": decode_png(result.original_png_base64, size),
        "regions.png": decode_png(result.boundaries_png_base64, size),
    }
    for name in TARGETS:
        target = result.targets[name]
        require(len(target.coefficients) == result.actual_regions, "region dimensions")
        require(target.parity.absolute_error <= PARITY_TOLERANCE, f"{name} parity")
        require(
            math.isclose(
                target.parity.live,
                target.metrics.original_prediction,
                abs_tol=1e-12,
                rel_tol=0,
            ),
            "original mask identity",
        )
        require(
            math.isclose(
                abs(target.parity.recorded - target.parity.live),
                target.parity.absolute_error,
                abs_tol=1e-12,
                rel_tol=0,
            ),
            "parity arithmetic",
        )
        if name in expected:
            require(
                math.isclose(
                    target.parity.recorded,
                    expected[name],
                    abs_tol=PARITY_TOLERANCE,
                    rel_tol=0,
                ),
                f"{name} recorded recommendation parity",
            )
        images[f"lime_{name}.png"] = decode_png(target.overlay_png_base64, size)
    status, stats_after, _ = call(base_url, "aesthetics/stats")
    require(status == 200 and stats_before == stats_after, "database counts unchanged")
    print("PASS: fixed scene, checkpoint and original scores for all 12 outputs")
    print("PASS: shared model calls, bounded PNGs, held-out fidelity metrics")
    print("PASS: prediction and asset counts unchanged")
    # Store aggregate JSON and separate verified previews, not base64 duplicates.
    report = result.model_dump(mode="json")
    del report["original_png_base64"], report["boundaries_png_base64"]
    for target in report["targets"].values():
        del target["overlay_png_base64"]
    report["preview_sha256"] = {
        name: hashlib.sha256(data).hexdigest() for name, data in images.items()
    }
    report["source_rank"] = args.rank
    report["database_counts_unchanged"] = True
    args.output_dir.parent.mkdir(parents=True, exist_ok=True)
    temp = Path(tempfile.mkdtemp(prefix=".visual-api-", dir=args.output_dir.parent))
    try:
        for name, data in images.items():
            (temp / name).write_bytes(data)
        (temp / "report.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        if args.output_dir.exists():
            raise FileExistsError(args.output_dir)
        temp.rename(args.output_dir)
    finally:
        if temp.exists():
            shutil.rmtree(temp)
    print(f"Model calls: {result.model_calls}; elapsed: {result.elapsed_seconds:.2f}s")
    for name in ("overall_score", "ColorHarmony", "Symmetry"):
        metrics = result.targets[name].metrics.heldout
        print(f"{name}: held-out R2={metrics.weighted_r2}; MAE={metrics.weighted_mae}")
    print(f"Report: {args.output_dir / 'report.json'}")
    print("VISUAL LIME API VALIDATION PASSED")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--rank", type=int, default=1)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--segmentation", choices=("slic", "grid"), default="slic")
    parser.add_argument("--regions", type=int, default=24)
    parser.add_argument("--samples", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--baseline", choices=("region_mean", "gray"), default="region_mean"
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
