"""Read-only live CPU smoke of the two-model HTTP serving contract."""

import argparse
import json
import math
import mimetypes
import re
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from uuid import uuid4

from visual_asset_intelligence.datasets.aadb import ATTRIBUTES
from visual_asset_intelligence.datasets.manifest import verify_manifest
from visual_asset_intelligence.schemas.aesthetics import AestheticPrediction
from visual_asset_intelligence.services.iaqa_runtime import MODEL_NAMES


def call(base, route, *, params=None, image=None):
    url = f"{base.rstrip('/')}/aesthetics/{route}"
    if params:
        url += "?" + urlencode(params)
    body = None
    headers = {}
    if image is not None:
        boundary = uuid4().hex
        name = "sample" + image.suffix.lower()
        mime = mimetypes.guess_type(name)[0] or "application/octet-stream"
        body = (
            (
                f"--{boundary}\r\n"
                f'Content-Disposition: form-data; name="file"; filename="{name}"\r\n'
                f"Content-Type: {mime}\r\n\r\n"
            ).encode()
            + image.read_bytes()
            + f"\r\n--{boundary}--\r\n".encode()
        )
        headers["Content-Type"] = f"multipart/form-data; boundary={boundary}"
    request = Request(url, data=body, headers=headers)
    try:
        with urlopen(request, timeout=180) as response:
            return response.status, json.load(response)
    except HTTPError as exc:
        return exc.code, json.load(exc)


def require(condition, label):
    if not condition:
        raise RuntimeError(f"Validation failed: {label}")


def load_config(base):
    status, body = call(base, "models")
    require(status == 200 and body["max_resident_models"] == 1, "model catalog")
    models = {entry["model"]: entry for entry in body["models"]}
    require(set(models) == set(MODEL_NAMES), "two declared models")
    return body, models


def scores(prediction):
    values = {row.name: row.score for row in prediction.attributes}
    require(len(values) == 11 and set(values) == set(ATTRIBUTES), "attribute names")
    output = [prediction.overall_score, *(values[name] for name in ATTRIBUTES)]
    require(all(math.isfinite(value) for value in output), "finite predictions")
    return output


def run(args):
    versions = {"teacher": args.teacher_version, "student": args.student_version}
    require(
        all(re.fullmatch(r"sha256-[a-f0-9]{64}", v) for v in versions.values())
        and versions["teacher"] != versions["student"],
        "distinct pinned model versions",
    )
    manifest = verify_manifest(args.manifest, Path.cwd())
    sample = min(manifest["samples"], key=lambda row: row["asset_id"])
    path = Path(sample["relative_path"])
    catalog, models = load_config(args.base_url)
    require(catalog["default_model"] == "teacher", "default Teacher selection")
    require(
        all(
            entry["configured"] and entry["device"] == "cpu"
            for entry in models.values()
        ),
        "both CPU models configured",
    )
    status, before = call(args.base_url, "stats")
    require(status == 200, "catalog counts before")
    code, _ = call(args.base_url, "predict", params={"model": "invalid"}, image=path)
    require(code == 422, "unknown model rejected")
    records = []
    previous = {}
    differences = {}
    scene = None
    for model, explicit in (
        ("teacher", False),
        ("student", True),
        ("student", True),
        ("teacher", True),
    ):
        status, body = call(
            args.base_url,
            "predict",
            params={"model": model} if explicit else None,
            image=path,
        )
        require(status == 200, f"{model} upload HTTP {status}")
        result = AestheticPrediction.model_validate(body)
        values = scores(result)
        require(
            result.asset_id is None
            and result.model_name == MODEL_NAMES[model]
            and result.model_version == versions[model],
            f"{model} response identity and upload scope",
        )
        if scene is None:
            scene = result.scene
        else:
            require(
                scene.label == result.scene.label
                and scene.class_index == result.scene.class_index,
                "same scene classifier result",
            )
        _, after_models = load_config(args.base_url)
        require(
            sum(row["model_loaded"] for row in after_models.values()) == 1
            and after_models[model]["model_loaded"]
            and after_models[model]["model_version"] == versions[model]
            and all(row["loaded_model"] == model for row in after_models.values()),
            "one resident model and correct loaded identity",
        )
        if model in previous:
            difference = max(
                abs(a - b) for a, b in zip(previous[model], values, strict=True)
            )
            require(difference <= 1e-6, f"{model} repeatability")
            differences[model] = difference
        else:
            previous[model] = values
        records.append(
            {
                "selection": model,
                "default_selection": not explicit,
                "prediction": result.model_dump(mode="json"),
            }
        )
        print(
            f"PASS: {model} | score={result.overall_score:.6f} | {result.scene.label}"
        )

    # Historical reads are allowed, but must never fall back to another model.
    read_checks = {}
    for model, other in (("teacher", "student"), ("student", "teacher")):
        route = f"results/{sample['asset_id']}"
        status, body = call(
            args.base_url,
            route,
            params={"model": model, "model_version": versions[model]},
        )
        require(status in (200, 404), f"{model} historical read")
        if status == 200:
            result = AestheticPrediction.model_validate(body)
            require(
                result.asset_id == sample["asset_id"]
                and result.model_name == MODEL_NAMES[model]
                and result.model_version == versions[model],
                "stored model identity",
            )
        read_checks[model] = status
        status, _ = call(
            args.base_url,
            route,
            params={"model": model, "model_version": versions[other]},
        )
        require(status == 404, "cross-model version rejected")
    status, after = call(args.base_url, "stats")
    require(status == 200 and before == after, "catalog counts unchanged")
    report = {
        "status": "passed",
        "scope": "read_only_http_smoke_not_benchmark",
        "manifest_sha256": manifest["manifest_sha256"],
        "asset_id": sample["asset_id"],
        "model_versions": versions,
        "max_repeat_abs_difference": differences,
        "historical_read_status": read_checks,
        "counts_unchanged": True,
        "counts_before": before,
        "counts_after": after,
        "records": records,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print("PASS: model versions, resident model limit and repeatability")
    print("PASS: no cross-model history fallback; catalog counts unchanged")
    print("Report:", args.output)
    print("MULTI-MODEL SERVING VALIDATION PASSED")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--teacher-version", required=True)
    parser.add_argument("--student-version", required=True)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/evaluation/mlops/multi_model_serving.json"),
    )
    run(parser.parse_args())


if __name__ == "__main__":
    main()
