"""Run aesthetic prediction using a known scene ID."""

import argparse
import json
from pathlib import Path

import torch

from visual_asset_intelligence.models.iaqa.predictor import (
    IAQAPredictor,
)
from visual_asset_intelligence.models.scene.labels import (
    SCENE_LABELS,
)


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--image",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--scene",
        type=int,
        choices=range(len(SCENE_LABELS)),
        required=True,
    )

    parser.add_argument(
        "--threads",
        type=int,
        default=4,
    )

    args = parser.parse_args()

    torch.set_num_threads(args.threads)

    predictor = IAQAPredictor()

    result = predictor.predict_image(
        args.image,
        args.scene,
    )

    result["scene_label"] = SCENE_LABELS[args.scene]

    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
