"""Select verified Open Images labels and load a separately reviewed joint test."""

from __future__ import annotations

import csv
import hashlib
import json
import shutil
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, TypedDict, cast
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qs, urlsplit
from urllib.request import Request, urlopen

import numpy as np
from PIL import Image, ImageOps

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence
    from typing import TextIO

    from numpy.typing import NDArray

OPEN_IMAGES = "https://storage.googleapis.com/openimages"
IMAGE_BUCKET = "https://open-images-dataset.s3.amazonaws.com"
ANNOTATION_URLS = {
    "train": f"{OPEN_IMAGES}/v5/train-annotations-human-imagelabels-boxable.csv",
    "validation": f"{OPEN_IMAGES}/v7/oidv7-val-annotations-human-imagelabels.csv",
    "test": f"{OPEN_IMAGES}/v7/oidv7-test-annotations-human-imagelabels.csv",
}
METADATA_URLS = {
    "train": f"{OPEN_IMAGES}/2018_04/train/train-images-boxable-with-rotation.csv",
    "validation": f"{OPEN_IMAGES}/2018_04/validation/validation-images-with-rotation.csv",
    "test": f"{OPEN_IMAGES}/2018_04/test/test-images-with-rotation.csv",
}
ANNOTATION_FILES = {
    "train": "train-labels.csv",
    "validation": "validation-labels-v7.csv",
    "test": "test-labels-v7.csv",
}
JOINT_STATES = {(0, 0): "neither", (1, 0): "dog only", (0, 1): "guitar only", (1, 1): "both"}
HUMAN_SOURCES = {"verification", "crowdsource-verification"}


@dataclass(frozen=True)
class Label:
    """One Open Images target and optional verified hard-negative contexts."""

    name: str
    open_images_id: str
    hard_negative_contexts: tuple[str, ...] = ()


LABELS = (
    Label("Dog", "/m/0bt9lr", ("/m/01yrx", "/m/0306r", "/m/0kmg4", "/m/0138tl")),
    Label("Guitar", "/m/0342h", ("/m/07y_7", "/m/01xqw", "/m/018j2", "/m/026t6", "/m/03m5k")),
)


@dataclass(frozen=True)
class ImageRecord:
    """Provenance and ordered labels for an original downloaded image.

    Targets contain 0 (absent), 1 (present), or -1 (unknown). The rotation is in
    degrees anticlockwise and is applied only when the image has no EXIF orientation.
    """

    image_id: str
    path: Path
    targets: tuple[int, ...]
    source_url: str
    license_url: str
    attribution: str
    scene_id: str
    download_url: str
    rotation: int = 0


class _ManifestImage(TypedDict):
    image_id: str
    path: str
    targets: list[int]
    source_url: str
    license_url: str
    attribution: str
    scene_id: str
    download_url: str
    rotation: int


def load_image(record: ImageRecord) -> NDArray[np.uint8]:
    """Return the upright RGB image as a uint8 array of shape (height, width, 3)."""
    with Image.open(record.path) as source:
        image = ImageOps.exif_transpose(source)
        if source.getexif().get(274, 1) == 1 and record.rotation:
            image = image.rotate(record.rotation, expand=True)
        return np.asarray(image.convert("RGB"))


def _download(url: str, destination: Path) -> None:
    if destination.exists():
        return
    if urlsplit(url).scheme != "https":
        msg = f"A secure HTTPS download URL is required: {url}"
        raise ValueError(msg)
    destination.parent.mkdir(parents=True, exist_ok=True)
    request = Request(url, headers={"User-Agent": "shapiq research image experiment/1.0"})  # noqa: S310 - HTTPS is checked above.
    with TemporaryDirectory(dir=destination.parent) as temp_directory:
        temporary = Path(temp_directory) / destination.name
        for attempt in range(4):
            try:
                with (
                    urlopen(request, timeout=30) as response,  # noqa: S310 - HTTPS is checked above.
                    temporary.open("wb") as stream,
                ):
                    shutil.copyfileobj(response, stream)
                    length = response.headers.get("Content-Length")
                    if length is not None and int(length) != stream.tell():
                        msg = f"Received an incomplete response for {url}."
                        raise URLError(msg)  # noqa: TRY301 - Retry truncated responses.
            except (HTTPError, URLError, TimeoutError) as error:
                transient = not isinstance(error, HTTPError) or error.code in {
                    408,
                    429,
                    500,
                    502,
                    503,
                    504,
                }
                if attempt == 3 or not transient:
                    msg = f"Download failed for {url}: {error}"
                    raise RuntimeError(msg) from error
                time.sleep(2**attempt)
            else:
                temporary.replace(destination)
                return


def _download_images(records: Sequence[ImageRecord], workers: int) -> None:
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for _ in pool.map(_download, (r.download_url for r in records), (r.path for r in records)):
            pass


def _verified_labels(path: Path, label_ids: set[str]) -> dict[str, dict[str, int]]:
    values: dict[str, dict[str, int]] = {}
    with path.open(newline="", encoding="utf-8") as source:
        for image_id, origin, label, confidence in _annotation_rows(source):
            if (
                label in label_ids
                and origin in HUMAN_SOURCES
                and confidence in {"0", "0.0", "1", "1.0"}
            ):
                known = values.setdefault(image_id, {})
                value = int(float(confidence))
                known[label] = value if known.get(label, value) == value else -1
    return values


def _annotation_rows(source: TextIO) -> Iterator[list[str]]:
    rows = csv.reader(source)
    if next(rows, []) != ["ImageID", "Source", "LabelName", "Confidence"]:
        msg = f"Unexpected annotation file columns in {source.name}."
        raise ValueError(msg)
    return rows


def _sample_ids(
    annotations: dict[str, dict[str, int]],
    labels: tuple[Label, ...],
    *,
    quota: int,
    hard_negatives: int,
    seed: int,
    excluded_ids: set[str],
) -> set[str]:
    """Choose each annotation stratum deterministically while keeping other labels intact."""
    available_ids = annotations.keys() - excluded_ids
    chosen: set[str] = set()
    for label in labels:
        for state in (1, 0):
            candidates = [
                i for i in available_ids if annotations[i].get(label.open_images_id) == state
            ]
            salt = f"{seed}|{label.open_images_id}|{state}|".encode()
            candidates.sort(key=lambda i: hashlib.sha256(salt + i.encode()).digest())
            if len(candidates) < quota:
                msg = f"{label.name} label {state}: found {len(candidates)}, need {quota}."
                raise ValueError(msg)
            if state == 1 or hard_negatives == 0:
                chosen.update(candidates[:quota])
                continue
            hard = [i for i in candidates if _is_hard_negative(annotations[i], label)]
            if len(hard) < hard_negatives:
                msg = f"{label.name}: only {len(hard)} verified hard negatives; need {hard_negatives}."
                raise ValueError(msg)
            selected_hard = set(hard[:hard_negatives])
            remaining = [i for i in candidates if i not in selected_hard]
            chosen.update(selected_hard)
            chosen.update(remaining[: quota - hard_negatives])
    return chosen


def _is_hard_negative(annotations: dict[str, int], label: Label) -> bool:
    return any(annotations.get(context) == 1 for context in label.hard_negative_contexts)


def _open_images_records(
    metadata_path: Path,
    image_directory: Path,
    split: str,
    annotations: dict[str, dict[str, int]],
    chosen: set[str],
    labels: tuple[Label, ...],
) -> tuple[ImageRecord, ...]:
    records = []
    with metadata_path.open(newline="", encoding="utf-8") as source:
        for row in csv.DictReader(source):
            image_id = row["ImageID"]
            if image_id not in chosen:
                continue
            rotation = row.get("Rotation", "nan")
            records.append(
                ImageRecord(
                    image_id=image_id,
                    path=image_directory / split / f"{image_id}.jpg",
                    targets=tuple(
                        annotations[image_id].get(label.open_images_id, -1) for label in labels
                    ),
                    source_url=row["OriginalLandingURL"],
                    license_url=row["License"],
                    attribution=row["Author"],
                    scene_id=f"open-images:{row['OriginalMD5'] or image_id}",
                    download_url=f"{IMAGE_BUCKET}/{split}/{image_id}.jpg",
                    rotation=0 if rotation in {"nan", ""} else int(float(rotation)) % 360,
                )
            )
    if missing := chosen - {r.image_id for r in records}:
        msg = f"Missing metadata for {len(missing)} selected Open Images {split} photos."
        raise ValueError(msg)
    return tuple(sorted(records, key=lambda record: record.image_id))


def _original_photo(url: str) -> str:
    parsed = urlsplit(url)
    host = parsed.netloc.removeprefix("www.")
    components = parsed.path.strip("/").split("/")
    if host == "flickr.com":
        if len(components) >= 3 and components[0] == "photos":
            return f"flickr.com/photos/{components[2]}"
        if components == ["photo.gne"] and (ids := parse_qs(parsed.query).get("id")):
            return f"flickr.com/photos/{ids[0]}"
    return f"{host}{parsed.path.rstrip('/')}"


def _perceptual_hash(record: ImageRecord) -> int:
    image = (
        Image.fromarray(load_image(record)).convert("L").resize((9, 8), Image.Resampling.LANCZOS)
    )
    luminance = np.asarray(image)
    comparisons = luminance[:, 1:] > luminance[:, :-1]
    return int.from_bytes(np.packbits(comparisons).tobytes())


def _deduplicate(
    records: Sequence[ImageRecord], existing: Sequence[ImageRecord] = ()
) -> tuple[ImageRecord, ...]:
    seen_scenes = {record.scene_id for record in existing}
    seen_urls = {_original_photo(record.source_url) for record in existing}
    seen_hashes = [_perceptual_hash(record) for record in existing]
    unique = []
    for record in records:
        url = _original_photo(record.source_url)
        if record.scene_id in seen_scenes or url in seen_urls:
            continue
        fingerprint = _perceptual_hash(record)
        if any((fingerprint ^ previous).bit_count() <= 4 for previous in seen_hashes):
            continue
        seen_scenes.add(record.scene_id)
        seen_urls.add(url)
        seen_hashes.append(fingerprint)
        unique.append(record)
    return tuple(unique)


def _save_split(path: Path, records: Sequence[ImageRecord], data_directory: Path) -> None:
    rows = [
        asdict(record) | {"path": record.path.relative_to(data_directory).as_posix()}
        for record in records
    ]
    with TemporaryDirectory(dir=path.parent) as temp_directory:
        temporary = Path(temp_directory) / path.name
        temporary.write_text(json.dumps(rows, indent=2), encoding="utf-8")
        temporary.replace(path)


def _load_split(path: Path, data_directory: Path) -> tuple[ImageRecord, ...]:
    rows = cast("list[_ManifestImage]", json.loads(path.read_text(encoding="utf-8")))
    return tuple(
        ImageRecord(
            image_id=row["image_id"],
            path=data_directory / row["path"],
            targets=tuple(row["targets"]),
            source_url=row["source_url"],
            license_url=row["license_url"],
            attribution=row["attribution"],
            scene_id=row["scene_id"],
            download_url=row["download_url"],
            rotation=row["rotation"],
        )
        for row in rows
    )


def prepare_open_images(
    data_directory: Path,
    *,
    seed: int,
    labels: tuple[Label, ...] = LABELS,
    holdout: Sequence[ImageRecord] = (),
    train_quota: int = 450,
    evaluation_quota: int = 80,
    hard_negatives: int = 100,
    workers: int = 8,
) -> dict[str, tuple[ImageRecord, ...]]:
    """Prepare official Open Images splits, sampling each known label state independently.

    Quotas are per label and state before deduplication. Reuse an image with two verified labels
    once within its split. The joint holdout wins duplicates, followed by test, validation, and
    train. Data stays under ``data_directory``. Returned IDs, targets, and paths share row order.
    """
    if min(train_quota, evaluation_quota, workers) < 1 or not 0 <= hard_negatives <= train_quota:
        msg = "Quotas and workers must be positive, and hard negatives must fit the training quota."
        raise ValueError(msg)
    if not labels or len({label.open_images_id for label in labels}) != len(labels):
        msg = "Configure at least one label and use unique Open Images label IDs."
        raise ValueError(msg)
    parameters = {
        "version": 2,
        "seed": seed,
        "labels": [asdict(label) for label in labels],
        "holdout": sorted(
            (
                record.image_id,
                record.scene_id,
                record.download_url,
                _original_photo(record.source_url),
                record.rotation,
                _perceptual_hash(record),
            )
            for record in holdout
        ),
        "train_quota": train_quota,
        "evaluation_quota": evaluation_quota,
        "hard_negatives": hard_negatives,
    }
    key = hashlib.sha256(json.dumps(parameters, sort_keys=True).encode()).hexdigest()[:16]
    manifest_directory = data_directory / "manifests" / key
    manifest_directory.mkdir(parents=True, exist_ok=True)
    annotations_directory = data_directory / "annotations"
    split_records: dict[str, tuple[ImageRecord, ...]] = {}
    excluded = tuple(holdout)
    for split in ("test", "validation", "train"):
        manifest = manifest_directory / f"{split}.json"
        if manifest.exists():
            records = _load_split(manifest, data_directory)
            _download_images(records, workers)
        else:
            records = _prepare_split(
                split,
                annotations_directory,
                data_directory,
                labels,
                excluded,
                quota=train_quota if split == "train" else evaluation_quota,
                hard_negatives=hard_negatives if split == "train" else 0,
                seed=seed,
                workers=workers,
            )
            _save_split(manifest, records, data_directory)
        split_records[split] = records
        excluded += records
    return split_records


def _prepare_split(
    split: str,
    annotations_directory: Path,
    data_directory: Path,
    labels: tuple[Label, ...],
    excluded: tuple[ImageRecord, ...],
    *,
    quota: int,
    hard_negatives: int,
    seed: int,
    workers: int,
) -> tuple[ImageRecord, ...]:
    annotation_path = annotations_directory / ANNOTATION_FILES[split]
    metadata_path = annotations_directory / f"{split}-images.csv"
    _download(ANNOTATION_URLS[split], annotation_path)
    _download(METADATA_URLS[split], metadata_path)
    label_ids = {label.open_images_id for label in labels}
    if hard_negatives:
        label_ids.update(context for label in labels for context in label.hard_negative_contexts)
    annotations = _verified_labels(annotation_path, label_ids)
    chosen = _sample_ids(
        annotations,
        labels,
        quota=quota,
        hard_negatives=hard_negatives,
        seed=seed,
        excluded_ids={record.image_id for record in excluded},
    )
    records = _open_images_records(
        metadata_path, data_directory / "images", split, annotations, chosen, labels
    )
    _download_images(records, workers)
    return _deduplicate(records, existing=excluded)


def load_joint_test(
    manifest: Path,
    data_directory: Path,
    *,
    minimum_per_state: int = 30,
    workers: int = 8,
) -> tuple[ImageRecord, ...]:
    """Check the reviewed Dog/Guitar manifest and materialize its independent test images.

    The CSV records each source, license, image author, review note and independent scene ID.
    Fewer than the required independent scenes in any state stops evaluation before training.
    """
    if min(minimum_per_state, workers) < 1:
        msg = "The minimum joint count and number of workers must be positive."
        raise ValueError(msg)
    if not manifest.is_file():
        msg = f"Reviewed joint-test manifest {manifest} is missing; need {minimum_per_state} independent images per state."
        raise FileNotFoundError(msg)
    with manifest.open(newline="", encoding="utf-8") as source:
        records = tuple(_joint_record(row, data_directory) for row in csv.DictReader(source))
    image_ids = {record.image_id for record in records}
    scene_ids = {record.scene_id for record in records}
    source_urls = {_original_photo(record.source_url) for record in records}
    if (
        len(records) != len(image_ids)
        or len(image_ids) != len(scene_ids)
        or len(scene_ids) != len(source_urls)
    ):
        msg = "The joint manifest must have unique image IDs, scene IDs, and original photo links."
        raise ValueError(msg)
    _check_joint_counts(records, minimum_per_state)
    _download_images(records, workers)
    unique = _deduplicate(records)
    if len(unique) != len(records):
        discarded = set(records) - set(unique)
        msg = f"Review near-duplicate joint-test images: {', '.join(sorted(r.image_id for r in discarded))}."
        raise ValueError(msg)
    return records


def _check_joint_counts(records: Sequence[ImageRecord], minimum: int) -> None:
    counts = Counter(record.targets for record in records)
    if any(counts[state] < minimum for state in JOINT_STATES):
        observed = ", ".join(f"{name} = {counts[state]}" for state, name in JOINT_STATES.items())
        msg = f"Joint-test gate requires {minimum} independent scenes per state. Observed: {observed}."
        raise ValueError(msg)


def _joint_record(row: dict[str, str], data_directory: Path) -> ImageRecord:
    required = (
        "image_id",
        "download_url",
        "source_url",
        "license_url",
        "attribution",
        "scene_id",
        "review_note",
    )
    if not all(row.get(field, "").strip() for field in required):
        msg = f"A joint-test row needs complete provenance and review evidence: {row.get('image_id')}."
        raise ValueError(msg)
    targets = (int(row["dog"]), int(row["guitar"]))
    if targets not in JOINT_STATES:
        msg = f"A joint-test row requires two verified binary labels: {row['image_id']}."
        raise ValueError(msg)
    key = hashlib.sha256(row["download_url"].encode()).hexdigest()[:24]
    return ImageRecord(
        image_id=row["image_id"],
        path=data_directory / "images" / "joint" / key,
        targets=targets,
        source_url=row["source_url"],
        license_url=row["license_url"],
        attribution=row["attribution"],
        scene_id=row["scene_id"],
        download_url=row["download_url"],
        rotation=int(row.get("rotation") or 0),
    )
