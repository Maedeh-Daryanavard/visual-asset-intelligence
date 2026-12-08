"""Run scene classification on a local image."""

import argparse
import json
import time
from pathlib import Path

from visual_asset_intelligence.models.scene.classifier import (
    SceneClassifier,
)


def main() -> None:
    """Run scene classification inference."""

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--image",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("weights/scene/best.pt"),
    )

    args = parser.parse_args()

    model = SceneClassifier(
        checkpoint_path=args.checkpoint,
        device="cpu",
    )

    start = time.perf_counter()

    result = model.predict_image(args.image)

    elapsed_ms = (time.perf_counter() - start) * 1000

    result["image"] = args.image.name
    result["inference_time_ms"] = round(
        elapsed_ms,
        3,
    )

    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
