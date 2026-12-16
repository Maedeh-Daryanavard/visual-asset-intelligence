"""Tests for reproducible dataset selection."""

import pytest

from visual_asset_intelligence.datasets.aadb import (
    parse_scene,
    parse_score,
    select_rows,
    sha256_file,
)


@pytest.fixture
def splits():
    return {
        "train": [
            {"ImageFile": "a.jpg", "scene": "0"},
            {"ImageFile": "b.jpg", "scene": "1"},
        ],
        "validation": [
            {"ImageFile": "c.jpg", "scene": "5"},
            {"ImageFile": "d.jpg", "scene": "3"},
        ],
        "test": [
            {"ImageFile": "d.jpg", "scene": "3"},
            {"ImageFile": "e.jpg", "scene": "5"},
            {"ImageFile": "f.jpg", "scene": ""},
            {"ImageFile": "g.jpg", "scene": "0"},
            {"ImageFile": "h.jpg", "scene": "5"},
        ],
    }


def test_exclude_split_overlap(splits):
    rows = select_rows(
        splits,
        split="test",
    )

    assert len(rows) == 4

    assert "d.jpg" not in {row["ImageFile"] for row in rows}


def test_allow_overlap(splits):
    rows = select_rows(
        splits,
        split="test",
        exclude_overlap=False,
    )

    assert len(rows) == 5


def test_reproducible_sampling(splits):
    first = select_rows(
        splits,
        split="test",
        limit=2,
        seed=42,
    )

    second = select_rows(
        splits,
        split="test",
        limit=2,
        seed=42,
    )

    assert first == second


def test_sample_size(splits):
    rows = select_rows(
        splits,
        split="test",
        limit=3,
    )

    assert len(rows) == 3


def test_scene_filter(splits):
    rows = select_rows(
        splits,
        split="test",
        scene="landscape",
    )

    assert len(rows) == 2

    assert all(row["scene"] == "5" for row in rows)


def test_require_scene(splits):
    rows = select_rows(
        splits,
        split="test",
        require_scene=True,
    )

    assert len(rows) == 3

    assert all(row["scene"] != "" for row in rows)


def test_missing_scene_preserved(splits):
    rows = select_rows(
        splits,
        split="test",
    )

    assert any(row["scene"] == "" for row in rows)


@pytest.mark.parametrize(
    "limit",
    [0, -1, 100],
)
def test_invalid_limit(splits, limit):
    with pytest.raises(ValueError):
        select_rows(
            splits,
            split="test",
            limit=limit,
        )


def test_unknown_split(splits):
    with pytest.raises(ValueError):
        select_rows(
            splits,
            split="unknown",
        )


def test_unknown_scene(splits):
    with pytest.raises(ValueError):
        select_rows(
            splits,
            split="test",
            scene="unknown",
        )


def test_empty_selection(splits):
    with pytest.raises(ValueError):
        select_rows(
            splits,
            split="test",
            scene="night",
        )


@pytest.mark.parametrize(
    "value,expected",
    [
        ("0", 0),
        ("5.0", 5),
        ("9", 9),
        ("", None),
        ("NaN", None),
        (None, None),
    ],
)
def test_parse_scene(value, expected):
    assert parse_scene(value) == expected


@pytest.mark.parametrize(
    "value",
    ["-1", "10", "2.5", "inf", "invalid"],
)
def test_invalid_scene(value):
    with pytest.raises(ValueError):
        parse_scene(value)


@pytest.mark.parametrize(
    "value",
    ["0", "0.5", "1"],
)
def test_valid_score(value):
    assert parse_score(value) == float(value)


@pytest.mark.parametrize(
    "value",
    ["-0.1", "1.1", "nan", "inf"],
)
def test_invalid_score(value):
    with pytest.raises(ValueError):
        parse_score(value)


def test_signed_attribute_score():
    assert (
        parse_score(
            "-0.8",
            lower=-1.0,
        )
        == -0.8
    )


def test_file_fingerprint(tmp_path):
    path = tmp_path / "image.jpg"

    path.write_bytes(b"first content")

    first = sha256_file(path)

    assert len(first) == 64
    assert sha256_file(path) == first

    path.write_bytes(b"second content")

    assert sha256_file(path) != first
