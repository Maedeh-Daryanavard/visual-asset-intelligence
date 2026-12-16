"""Integration tests for dataset manifests."""

import csv
import json

import pytest
from PIL import Image

from visual_asset_intelligence.datasets.aadb import (
    ATTRIBUTES,
    SPLIT_FILES,
    build_manifest,
    sha256_file,
    stratified_sample,
)
from visual_asset_intelligence.datasets.manifest import (
    calculate_manifest_hash,
    verify_manifest,
)


def write_csv(path, columns, rows):
    with path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=columns,
        )

        writer.writeheader()
        writer.writerows(rows)


@pytest.fixture
def dataset(tmp_path):
    annotations = tmp_path / "data/annotations"
    images = tmp_path / "data/raw/images"

    annotations.mkdir(parents=True)
    images.mkdir(parents=True)

    filenames = [
        "train.jpg",
        "validation.jpg",
        "test_a.jpg",
        "test_b.jpg",
    ]

    for index, name in enumerate(filenames):
        Image.new(
            "RGB",
            (16, 16),
            color=(index * 50, 0, 0),
        ).save(images / name)

    split_names = {
        "train": ["train.jpg"],
        "validation": ["validation.jpg"],
        "test": ["test_a.jpg", "test_b.jpg"],
    }

    for split, names in split_names.items():
        rows = []

        for name in names:
            row = {
                "ImageFile": name,
                "score": 0.6,
                "scene": 5,
                **{attribute: 0.2 for attribute in ATTRIBUTES},
            }

            rows.append(row)

        write_csv(
            annotations / SPLIT_FILES[split],
            ["ImageFile", "score", "scene", *ATTRIBUTES],
            rows,
        )

    write_csv(
        annotations / "matches.csv",
        ["AADB_image", "CADB_image", "hamming_distance"],
        [
            {
                "AADB_image": name,
                "CADB_image": name,
                "hamming_distance": 0,
            }
            for name in filenames
        ],
    )

    write_csv(
        annotations / "missed_aadb.csv",
        ["AADB_image_not_in_CADB"],
        [],
    )

    return tmp_path


def save_manifest(root, manifest):
    manifest["manifest_sha256"] = calculate_manifest_hash(manifest)

    path = root / "manifest.json"

    path.write_text(
        json.dumps(manifest),
        encoding="utf-8",
    )

    return path


def test_manifest_round_trip(dataset):
    manifest = build_manifest(
        project_root=dataset,
        split="test",
    )

    path = save_manifest(dataset, manifest)

    verified = verify_manifest(path, dataset)

    assert verified == manifest
    assert verified["sample_size"] == 2

    assert all(
        sample["scene_label_source"] == "cadb_match" for sample in verified["samples"]
    )


def test_manifest_reproducibility(dataset):
    first = build_manifest(
        project_root=dataset,
        split="test",
        limit=1,
        seed=42,
    )

    second = build_manifest(
        project_root=dataset,
        split="test",
        limit=1,
        seed=42,
    )

    assert first == second


def test_modified_image_rejected(dataset):
    manifest = build_manifest(
        project_root=dataset,
        split="test",
    )

    path = save_manifest(dataset, manifest)

    image = dataset / manifest["samples"][0]["relative_path"]

    image.write_bytes(b"modified content")

    with pytest.raises(
        ValueError,
        match="Image fingerprint mismatch",
    ):
        verify_manifest(path, dataset)


def test_modified_annotation_rejected(dataset):
    manifest = build_manifest(
        project_root=dataset,
        split="test",
    )

    path = save_manifest(dataset, manifest)

    annotation = dataset / "data/annotations" / SPLIT_FILES["test"]

    with annotation.open("a", encoding="utf-8") as file:
        file.write("\n")

    with pytest.raises(
        ValueError,
        match="Annotation fingerprint mismatch",
    ):
        verify_manifest(path, dataset)


def test_modified_manifest_rejected(dataset):
    manifest = build_manifest(
        project_root=dataset,
        split="test",
    )

    path = save_manifest(dataset, manifest)

    manifest["seed"] = 999

    path.write_text(
        json.dumps(manifest),
        encoding="utf-8",
    )

    with pytest.raises(
        ValueError,
        match="Manifest fingerprint mismatch",
    ):
        verify_manifest(path, dataset)


def test_content_safe_selection(dataset):
    image = dataset / "data/raw/images/test_a.jpg"

    report = {
        "clean_test_filenames": ["test_a.jpg"],
        "clean_test_image_count": 1,
        "image_fingerprints": {
            "test_a.jpg": sha256_file(image),
        },
    }

    report_path = dataset / "audit.json"

    report_path.write_text(
        json.dumps(report),
        encoding="utf-8",
    )

    manifest = build_manifest(
        project_root=dataset,
        split="test",
        integrity_report=report_path,
    )

    assert manifest["sample_size"] == 1
    assert manifest["content_overlap_excluded"]
    assert manifest["samples"][0]["filename"] == "test_a.jpg"


def test_stale_audit_rejected(dataset):
    report_path = dataset / "audit.json"

    report_path.write_text(
        json.dumps(
            {
                "clean_test_filenames": ["test_a.jpg"],
                "clean_test_image_count": 1,
                "image_fingerprints": {
                    "test_a.jpg": "0" * 64,
                },
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(
        ValueError,
        match="Image differs from integrity audit",
    ):
        build_manifest(
            project_root=dataset,
            split="test",
            integrity_report=report_path,
        )


@pytest.fixture
def scene_rows():
    return [
        {
            "ImageFile": f"{scene}_{index}.jpg",
            "scene": scene,
        }
        for scene, count in [
            ("0", 10),
            ("3", 80),
            ("5", 8),
            ("", 2),
        ]
        for index in range(count)
    ]


def test_stratified_sample_size(scene_rows):
    result = stratified_sample(
        scene_rows,
        limit=20,
    )

    assert len(result) == 20
    assert len({row["ImageFile"] for row in result}) == 20


def test_stratified_scene_coverage(scene_rows):
    result = stratified_sample(
        scene_rows,
        limit=20,
    )

    assert {row["scene"] for row in result} == {
        "0",
        "3",
        "5",
        "",
    }


def test_stratified_reproducibility(scene_rows):
    first = stratified_sample(
        scene_rows,
        limit=20,
        seed=42,
    )

    second = stratified_sample(
        list(reversed(scene_rows)),
        limit=20,
        seed=42,
    )

    assert first == second


def test_stratified_full_dataset(scene_rows):
    result = stratified_sample(
        scene_rows,
        limit=len(scene_rows),
    )

    assert len(result) == len(scene_rows)


def test_stratified_insufficient_limit(scene_rows):
    with pytest.raises(ValueError):
        stratified_sample(
            scene_rows,
            limit=2,
        )
