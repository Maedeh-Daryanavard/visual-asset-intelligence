"""Check CPU inference against a separate transcription of the notebook forward."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from visual_asset_intelligence.datasets.manifest import verify_manifest
from visual_asset_intelligence.models.hybrid_student.predictor import (
    DEFAULT_CHECKPOINT,
    HybridStudentPredictor,
)
from visual_asset_intelligence.models.iaqa.preprocessing import preprocess_iaqa_image
from visual_asset_intelligence.models.scene.labels import SCENE_TO_INDEX
from visual_asset_intelligence.preprocessing.image import load_rgb_image

RTOL = 1e-6
ATOL = 1e-6


@torch.inference_mode()
def notebook_reference(model, config, image, scene_index):
    """Independent forward control flow; shares loaded tensors, not predictor code."""
    x = preprocess_iaqa_image(image, config.teacher_size).unsqueeze(0)
    x = F.interpolate(
        x,
        size=(config.student_size, config.student_size),
        mode="bilinear",
        align_corners=False,
        antialias=True,
    )
    scenes = torch.tensor([scene_index], dtype=torch.long)
    predictions = []
    for view in (x, x.flip(-1)):
        z = model.encoder(view)
        current = model.fc1(
            model.dropout(model.norm(torch.cat([z, model.scene(scenes)], dim=1)))
        )
        v1 = torch.full_like(current, 0.5)
        v2 = current.new_full((len(view), model.fc2.out_features), 0.5)
        sum2 = torch.zeros_like(v2)
        current = current.clamp(0, 1)
        for _ in range(config.time_steps):
            v1 = v1 + current
            sp1 = (v1 >= 1).to(v1.dtype)
            v1 = v1 - sp1
            v2 = v2 + model.fc2(sp1)
            sp2 = (v2 >= 1).to(v2.dtype)
            v2 = v2 - sp2
            sum2 = sum2 + sp2
        raw = model.readout(sum2 / float(config.time_steps))
        score = model.score_mu + model.score_sd * raw[:, :1]
        attrs = torch.where(
            model.is01[None, :], raw[:, 1:].sigmoid(), raw[:, 1:].tanh()
        )
        predictions.append(torch.cat([score, attrs], 1))
    return torch.stack(predictions).mean(0)[0].numpy()


def result_vector(result, attributes):
    return np.array(
        [result["overall_score"], *(result["attributes"][a] for a in attributes)],
        dtype=np.float64,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--expected-sha256", required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4, choices=range(1, 9))
    parser.add_argument("--scene-limit", type=int, default=5, choices=range(1, 11))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    manifest = verify_manifest(args.manifest, Path.cwd())
    selected = {}
    for sample in sorted(manifest["samples"], key=lambda row: row["asset_id"]):
        label = sample.get("reference_scene_label")
        if label in SCENE_TO_INDEX and label not in selected:
            selected[label] = sample
    samples = [selected[label] for label in SCENE_TO_INDEX if label in selected]
    samples = samples[: args.scene_limit]
    if len(samples) != args.scene_limit:
        raise ValueError("Insufficient distinct labeled scenes in manifest.")

    predictor = HybridStudentPredictor(
        args.checkpoint, expected_sha256=args.expected_sha256
    )
    records = []
    first = None
    for sample in samples:
        image = load_rgb_image(sample["relative_path"])
        label = sample["reference_scene_label"]
        scene = SCENE_TO_INDEX[label]
        result = predictor.predict(image, scene)
        observed = result_vector(result, predictor.config.attributes)
        reference = notebook_reference(predictor.model, predictor.config, image, scene)
        np.testing.assert_allclose(observed, reference, rtol=RTOL, atol=ATOL)
        diff = float(np.max(np.abs(observed - reference)))
        if first is None:
            first = (image, scene, observed)
        records.append(
            {
                "asset_id": sample["asset_id"],
                "reference_scene": label,
                "scene_index": scene,
                "overall_score": result["overall_score"],
                "attributes": result["attributes"],
                "reference_max_abs_diff": diff,
                "inference_time_ms": result["inference_time_ms"],
            }
        )
        print(f"PASS: {label}: score={observed[0]:.6f}; max diff={diff:.3g}")

    image, scene, previous = first
    after = result_vector(predictor.predict(image, scene), predictor.config.attributes)
    np.testing.assert_allclose(previous, after, rtol=RTOL, atol=ATOL)
    repeat_diff = float(np.max(np.abs(previous - after)))
    report = {
        "status": "passed",
        "scope": "reference_scene_cpu_smoke_not_benchmark",
        "manifest_sha256": manifest["manifest_sha256"],
        "model_name": predictor.model_name,
        "model_version": predictor.model_version,
        "device": "cpu",
        "torch_version": str(torch.__version__),
        "threads": args.threads,
        "deployment_parameters": predictor.parameter_count,
        "time_steps": predictor.config.time_steps,
        "tta_views": predictor.config.tta_views,
        "reference_rtol": RTOL,
        "reference_atol": ATOL,
        "images": len(records),
        "max_reference_abs_diff": max(r["reference_max_abs_diff"] for r in records),
        "repeat_max_abs_diff": repeat_diff,
        "records": records,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print("Deployment parameters:", predictor.parameter_count)
    print("Maximum reference difference:", report["max_reference_abs_diff"])
    print("Repeat difference:", repeat_diff)
    print("Report:", args.output)
    print("HYBRID STUDENT CPU VALIDATION PASSED")


if __name__ == "__main__":
    main()
