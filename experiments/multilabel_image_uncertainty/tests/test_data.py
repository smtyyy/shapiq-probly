"""Offline checks for frozen test data and verified Open Images labels."""

from __future__ import annotations

import csv
from dataclasses import replace
from typing import TYPE_CHECKING
from unittest.mock import Mock

import numpy as np
import pytest
from experiments.multilabel_image_uncertainty import data
from experiments.multilabel_image_uncertainty.data import (
    JOINT_STATES,
    ImageRecord,
    Label,
    _deduplicate,
    _sample_ids,
    _verified_labels,
    load_image,
    load_joint_test,
)
from PIL import Image

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path


def test_verified_annotations_keep_unknowns_and_conflicts(tmp_path: Path) -> None:
    annotation_file = tmp_path / "labels.csv"
    annotation_file.write_text(
        "ImageID,Source,LabelName,Confidence\n"
        "a,verification,dog,1.0\n"
        "a,machine,guitar,1\n"
        "b,verification,dog,0.0\n"
        "b,crowdsource-verification,dog,1\n"
        "b,verification,dog,0\n"
        "b,crowdsource-verification,guitar,1\n"
        "c,verification,out_of_scope,1\n",
        encoding="utf-8",
    )
    targets = _verified_labels(annotation_file, {"dog", "guitar"})
    assert targets == {"a": {"dog": 1}, "b": {"dog": -1, "guitar": 1}}


def test_sampling_is_deterministic_and_requires_verified_hard_negative() -> None:
    annotations = {
        "a": {"dog": 1},
        "b": {"dog": 1},
        "c": {"dog": 0},
        "d": {"dog": 0, "toy": 1},
        "e": {"dog": 0, "toy": -1},
    }
    label = Label("Dog", "dog", ("toy",))
    selected = _sample_ids(
        annotations, (label,), quota=1, hard_negatives=1, seed=2, excluded_ids={"a"}
    )
    shuffled = dict(reversed(list(annotations.items())))
    assert selected == {"b", "d"}
    assert (
        _sample_ids(shuffled, (label,), quota=1, hard_negatives=1, seed=2, excluded_ids={"a"})
        == selected
    )
    with pytest.raises(ValueError, match="verified hard negatives"):
        _sample_ids(annotations, (label,), quota=1, hard_negatives=1, seed=2, excluded_ids={"d"})


def _joint_rows() -> Iterator[dict[str, str]]:
    for index, (dog, guitar) in enumerate(JOINT_STATES):
        yield {
            "image_id": f"photo-{index}",
            "download_url": f"https://example.com/image-{index}.jpg",
            "source_url": f"https://example.com/item-{index}",
            "license_url": "https://creativecommons.org/licenses/by/4.0/",
            "attribution": "Author",
            "scene_id": f"scene-{index}",
            "review_note": "Held-out label check",
            "dog": str(dog),
            "guitar": str(guitar),
        }


def _write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def test_joint_test_requires_each_state_and_unique_scenes(tmp_path: Path) -> None:
    manifest = tmp_path / "joint.csv"
    rows = list(_joint_rows())
    _write_csv(manifest, rows[:-1])
    with pytest.raises(ValueError, match="both = 0"):
        load_joint_test(manifest, tmp_path, minimum_per_state=1)
    rows[-1]["scene_id"] = rows[0]["scene_id"]
    _write_csv(manifest, rows)
    with pytest.raises(ValueError, match="unique image IDs, scene IDs"):
        load_joint_test(manifest, tmp_path, minimum_per_state=1)


def test_joint_test_checks_provenance_and_photo_aliases(tmp_path: Path) -> None:
    manifest = tmp_path / "joint.csv"
    rows = list(_joint_rows())
    rows[0]["license_url"] = ""
    _write_csv(manifest, rows)
    with pytest.raises(ValueError, match="complete provenance"):
        load_joint_test(manifest, tmp_path, minimum_per_state=1)
    rows[0]["license_url"] = rows[1]["license_url"]
    rows[0]["source_url"] = "https://www.flickr.com/photos/author/12345/"
    rows[1]["source_url"] = "https://flickr.com/photo.gne?id=12345"
    _write_csv(manifest, rows)
    with pytest.raises(ValueError, match="original photo links"):
        load_joint_test(manifest, tmp_path, minimum_per_state=1)


def _image_record(path: Path, image_id: str, *, rotation: int = 0) -> ImageRecord:
    return ImageRecord(
        image_id=image_id,
        path=path,
        targets=(0, 1),
        source_url=f"https://example.com/{image_id}",
        license_url="https://creativecommons.org/licenses/by/4.0/",
        attribution="Author",
        scene_id=image_id,
        download_url=f"https://example.com/{image_id}.jpg",
        rotation=rotation,
    )


def test_deduplication_preserves_existing_holdout(tmp_path: Path) -> None:
    original_path = tmp_path / "original.png"
    resized_path = tmp_path / "resized.jpg"
    different_path = tmp_path / "different.png"
    rng = np.random.default_rng(42)
    pixels = rng.integers(0, 256, (64, 64, 3), dtype=np.uint8)
    Image.fromarray(pixels).save(original_path)
    Image.fromarray(pixels).resize((32, 32)).save(resized_path)
    Image.fromarray(rng.integers(0, 256, (64, 64, 3), dtype=np.uint8)).save(different_path)
    original = _image_record(original_path, "holdout")
    resized = _image_record(resized_path, "reposted")
    different = _image_record(different_path, "unrelated")
    assert _deduplicate((resized, different), existing=(original,)) == (different,)


def test_open_images_rotation_does_not_repeat_exif_transform(tmp_path: Path) -> None:
    with_exif = tmp_path / "exif.jpg"
    without_exif = tmp_path / "metadata.jpg"
    raw_image = Image.new("RGB", (6, 8), color="red")
    exif = raw_image.getexif()
    exif[274] = 8
    raw_image.save(with_exif, exif=exif)
    raw_image.save(without_exif)
    assert load_image(_image_record(with_exif, "first", rotation=90)).shape == (6, 8, 3)
    assert load_image(_image_record(without_exif, "second", rotation=90)).shape == (6, 8, 3)


def test_split_cache_tracks_holdout_duplicate_keys(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    prepare_split = Mock(return_value=())
    monkeypatch.setattr(data, "_prepare_split", prepare_split)
    holdout = replace(
        _image_record(tmp_path / "holdout.png", "holdout"),
        source_url="https://www.flickr.com/photos/author/12345/",
    )
    rng = np.random.default_rng(42)
    Image.fromarray(rng.integers(0, 256, (64, 64, 3), dtype=np.uint8)).save(holdout.path)

    data.prepare_open_images(tmp_path, seed=0, holdout=(holdout,))
    assert prepare_split.call_count == 3
    alias = replace(holdout, source_url="https://flickr.com/photo.gne?id=12345")
    data.prepare_open_images(tmp_path, seed=0, holdout=(alias,))
    assert prepare_split.call_count == 3

    other_source = replace(holdout, source_url="https://www.flickr.com/photos/author/67890/")
    data.prepare_open_images(tmp_path, seed=0, holdout=(other_source,))
    assert prepare_split.call_count == 6
    data.prepare_open_images(tmp_path, seed=0, holdout=(replace(holdout, rotation=90),))
    assert prepare_split.call_count == 9

    Image.fromarray(rng.integers(0, 256, (64, 64, 3), dtype=np.uint8)).save(holdout.path)
    data.prepare_open_images(tmp_path, seed=0, holdout=(holdout,))
    assert prepare_split.call_count == 12
