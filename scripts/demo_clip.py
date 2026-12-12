"""Demonstrate CLIP image-text similarity."""

import argparse
from pathlib import Path

import numpy as np
import torch

from visual_asset_intelligence.embeddings.clip import CLIPEmbedder


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--image",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--threads",
        type=int,
        default=4,
    )

    args = parser.parse_args()

    if args.threads < 1:
        parser.error("--threads must be positive.")

    torch.set_num_threads(args.threads)

    prompts = [
        "A mountain landscape",
        "A modern building",
        "A photograph of a person",
        "An indoor room",
        "A photograph of an animal",
        "A city street",
        "A photograph of flowers",
        "A night landscape",
    ]

    embedder = CLIPEmbedder()

    image_vector = embedder.embed_image(args.image)

    text_vectors = embedder.embed_texts(prompts)

    similarities = text_vectors @ image_vector

    ranking = np.argsort(-similarities)

    print(f"\nImage: {args.image.name}")
    print(f"Image embedding: {image_vector.shape}")
    print(f"Text embeddings: {text_vectors.shape}")

    print("\nRanked text descriptions:\n")

    for rank, index in enumerate(ranking, start=1):
        print(f"{rank:2d}. {prompts[index]:35s} {similarities[index]:.4f}")


if __name__ == "__main__":
    main()
