"""Prepare documented Open Images splits for the four-label image demo."""

from __future__ import annotations

import csv
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from hashlib import file_digest, sha256
from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from time import sleep
from typing import TYPE_CHECKING
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qs, urlsplit
from urllib.request import urlopen

import numpy as np
from PIL import Image, ImageOps

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray

OPEN_IMAGES = "https://storage.googleapis.com/openimages"
CVDF = "https://open-images-dataset.s3.amazonaws.com"
ANNOTATIONS = {
    "train": (
        "train-labels.csv",
        f"{OPEN_IMAGES}/v5/train-annotations-human-imagelabels-boxable.csv",
    ),
    "validation": (
        "validation-labels-v7.csv",
        f"{OPEN_IMAGES}/v7/oidv7-val-annotations-human-imagelabels.csv",
    ),
    "test": (
        "test-labels-v7.csv",
        f"{OPEN_IMAGES}/v7/oidv7-test-annotations-human-imagelabels.csv",
    ),
}
LABEL_NAMES = ("Dog", "Guitar", "Hat", "Lamp")
LABEL_IDS = ("/m/0bt9lr", "/m/0342h", "/m/02dl1y", "/m/0dtln")
HARD_NEGATIVE_CONTEXTS = (
    ("/m/01yrx", "/m/0306r", "/m/0kmg4", "/m/0138tl"),  # Cat, Fox, Teddy bear, Toy
    ("/m/07y_7", "/m/01xqw", "/m/018j2", "/m/026t6", "/m/03m5k"),  # Other instruments
    ("/m/0zvk5", "/m/017ftj", "/m/02h19r"),  # Helmet, Sunglasses, Scarf
    ("/m/01kb5b", "/m/0c06p", "/m/0d4v4", "/m/04bcr3", "/m/01mzpv"),  # Lighting and indoor context
)
TRAIN_PER_STATE = 450
HARD_NEGATIVES = 100
EVALUATION_PER_STATE = 80
LAMP_VALIDATION_MIN_PER_STATE = 40


@dataclass(frozen=True, slots=True)
class Photo:
    """One upright source image and its independently verified marginal targets."""

    image_id: str
    split: str
    targets: tuple[int, ...]
    hard_negatives: tuple[bool, ...]
    source_url: str
    license_url: str
    author: str
    rotation: int
    original_md5: str

    @property
    def download_url(self) -> str:
        """Return the official per-image JPEG URL."""
        return f"{CVDF}/{self.split}/{self.image_id}.jpg"

    def path(self, cache: Path) -> Path:
        """Return the local cache path for this image."""
        return cache / "images" / self.split / f"{self.image_id}.jpg"


def _download(url: str, path: Path) -> None:
    if path.is_file():
        return
    if urlsplit(url).netloc not in {
        "storage.googleapis.com",
        "open-images-dataset.s3.amazonaws.com",
    }:
        msg = "Expected an official public Open Images download URL."
        raise ValueError(msg)
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as folder:
        local = Path(folder) / path.name
        for attempt in range(4):
            try:
                with (
                    urlopen(url, timeout=30) as response,  # noqa: S310 - fixed HTTPS Open Images sources
                    local.open("wb") as stream,
                ):
                    copyfileobj(response, stream)
                    announced = response.headers.get("Content-Length")
                    if announced and stream.tell() != int(announced):
                        msg = f"Incomplete Open Images download: {url}"
                        raise URLError(msg)  # noqa: TRY301 - retry partial downloads
            except (URLError, TimeoutError) as error:
                if attempt == 3 or (
                    isinstance(error, HTTPError)
                    and error.code not in {408, 429, 500, 502, 503, 504}
                ):
                    msg = f"Could not download {url}: {error}"
                    raise RuntimeError(msg) from error
                sleep(2**attempt)
            else:
                local.replace(path)
                return


def _labels(path: Path, *, include_context: bool) -> dict[str, dict[str, int]]:
    wanted = set(LABEL_IDS)
    if include_context:
        wanted.update(label for contexts in HARD_NEGATIVE_CONTEXTS for label in contexts)
    verified = {"verification", "crowdsource-verification"}
    values: dict[str, dict[str, int]] = {}
    with path.open(newline="", encoding="utf-8") as source:
        rows = csv.reader(source)
        if next(rows, []) != ["ImageID", "Source", "LabelName", "Confidence"]:
            msg = f"Unexpected label columns in {path}."
            raise ValueError(msg)
        for image, origin, label, confidence in rows:
            if label in wanted and origin in verified and confidence in {"0", "1", "0.0", "1.0"}:
                labels = values.setdefault(image, {})
                value = int(float(confidence))
                labels[label] = value if labels.get(label, value) == value else -1
    return values


def _choose(verified: dict[str, dict[str, int]], split: str, seed: int) -> set[str]:
    selected: set[str] = set()
    for name, label, contexts in zip(LABEL_NAMES, LABEL_IDS, HARD_NEGATIVE_CONTEXTS, strict=True):
        for state in (0, 1):
            salt = f"{seed}|{label}|{state}|".encode()
            pool = [image_id for image_id, row in verified.items() if row.get(label) == state]
            pool.sort(key=lambda image_id: sha256(salt + image_id.encode()).digest())
            quota = TRAIN_PER_STATE if split == "train" else EVALUATION_PER_STATE
            if split == "validation" and name == "Lamp":
                if len(pool) < LAMP_VALIDATION_MIN_PER_STATE:
                    msg = f"Lamp validation lacks confirmed examples for state {state}."
                    raise ValueError(msg)
                quota = len(pool)
            if len(pool) < quota:
                msg = (
                    f"{split}: {name} has {len(pool)} verified state {state} images, needs {quota}."
                )
                raise ValueError(msg)
            hard = set()
            if split == "train" and state == 0:
                confirmed = [i for i in pool if any(verified[i].get(c) == 1 for c in contexts)]
                if len(confirmed) < HARD_NEGATIVES:
                    msg = f"{name} has only {len(confirmed)} verified hard negative candidates."
                    raise ValueError(msg)
                hard.update(confirmed[:HARD_NEGATIVES])
                selected.update(hard)
            available = [image for image in pool if image not in hard]
            selected.update(available[: quota - len(hard)])
    return selected


def _photo_key(url: str) -> str:
    parsed = urlsplit(url)
    host = parsed.netloc.removeprefix("www.")
    path = parsed.path.strip("/").split("/")
    if host == "flickr.com":
        if len(path) >= 3 and path[0] == "photos":
            return f"flickr.com/photos/{path[2]}"
        if path == ["photo.gne"] and (ids := parse_qs(parsed.query).get("id")):
            return f"flickr.com/photos/{ids[0]}"
    return f"{host}{parsed.path.rstrip('/')}"


def _photos(
    path: Path, split: str, selected: set[str], labels: dict[str, dict[str, int]]
) -> list[Photo]:
    photos = []
    with path.open(newline="", encoding="utf-8") as source:
        for row in csv.DictReader(source):
            image_id = row["ImageID"]
            if image_id not in selected:
                continue
            known = labels[image_id]
            targets = tuple(known.get(label, -1) for label in LABEL_IDS)
            hard = tuple(
                target == 0 and any(known.get(context) == 1 for context in contexts)
                for target, contexts in zip(targets, HARD_NEGATIVE_CONTEXTS, strict=True)
            )
            rotation = row.get("Rotation", "nan")
            photos.append(
                Photo(
                    image_id,
                    split,
                    targets,
                    hard,
                    row["OriginalLandingURL"],
                    row["License"],
                    row["Author"],
                    0 if rotation in {"nan", ""} else int(float(rotation)) % 360,
                    row["OriginalMD5"],
                )
            )
    if len(photos) != len(selected):
        msg = f"Missing or duplicated source metadata for some {split} photos."
        raise ValueError(msg)
    return sorted(photos, key=lambda photo: photo.image_id)


def load_photo(path: Path, rotation: int) -> NDArray[np.uint8]:
    """Decode an upright RGB image from its cached original pixels."""
    with Image.open(path) as raw:
        orientation = raw.getexif().get(274)
        image = ImageOps.exif_transpose(raw).convert("RGB")
        if rotation and orientation in (None, 1):
            image = image.rotate(rotation, expand=True)
        return np.asarray(image)


def photo_fingerprint(pixels: NDArray[np.uint8]) -> int:
    """Compute a 64-bit difference hash from upright image pixels."""
    gray = Image.fromarray(pixels).convert("L").resize((9, 8), Image.Resampling.LANCZOS)
    grid = np.asarray(gray)
    return int.from_bytes(np.packbits(grid[:, 1:] > grid[:, :-1]).tobytes())


def _local_path(photo: Photo, cache: Path, existing_images: Path | None) -> Path:
    relpath = Path(photo.split) / f"{photo.image_id}.jpg"
    if existing_images is not None and (existing_images / relpath).is_file():
        return existing_images / relpath
    path = photo.path(cache)
    _download(photo.download_url, path)
    return path


def _inspect(photo: Photo, cache: Path, existing_images: Path | None) -> tuple[Path, str, int]:
    path = _local_path(photo, cache, existing_images)
    return (
        path,
        sha256(path.read_bytes()).hexdigest(),
        photo_fingerprint(load_photo(path, photo.rotation)),
    )


class PhotoIndex:
    """Keep canonical sources, originals and near-identical photos in just one split."""

    def __init__(self, held_out: Sequence[tuple[str, int]]) -> None:
        """Reserve the original held-out source IDs and hashes before processing any split."""
        self.sources = {_photo_key(url) for url, _ in held_out if url}
        self._fingerprints = [fingerprint for _, fingerprint in held_out]
        self._originals: set[str] = set()
        self._ids: set[str] = set()

    def add(self, photo: Photo, fingerprint: int) -> bool:
        """Return whether this row is distinct from every accepted or reserved photo."""
        source = _photo_key(photo.source_url)
        if (
            photo.image_id in self._ids
            or source in self.sources
            or photo.original_md5 in self._originals
            or any((fingerprint ^ older).bit_count() <= 4 for older in self._fingerprints)
        ):
            return False
        if not (photo.source_url and photo.license_url and photo.author):
            msg = f"Incomplete license metadata for {photo.image_id}."
            raise ValueError(msg)
        self._ids.add(photo.image_id)
        self.sources.add(source)
        if photo.original_md5:
            self._originals.add(photo.original_md5)
        self._fingerprints.append(fingerprint)
        return True


def validate_splits(splits: dict[str, list[Photo]]) -> None:
    """Require both known outcomes for every label in every split."""
    for split, photos in splits.items():
        labels = np.asarray([photo.targets for photo in photos])
        if not photos or not ((labels == 0).any(axis=0) & (labels == 1).any(axis=0)).all():
            msg = f"Each label needs both verified classes after {split} deduplication."
            raise ValueError(msg)


def prepare_splits(
    cache: Path,
    *,
    seed: int,
    held_out: Sequence[tuple[str, int]],
    annotations: Path | None = None,
    existing_images: Path | None = None,
    workers: int = 20,
) -> tuple[dict[str, list[Photo]], dict[str, Path], dict[str, object]]:
    """Select public photographs, exclude demonstration images and record data provenance."""
    annotation_cache = cache / "annotations" if annotations is None else annotations
    splits: dict[str, list[Photo]] = {}
    local_paths: dict[str, Path] = {}
    rows: list[dict[str, object]] = []
    source_checksums: dict[str, str] = {}
    index = PhotoIndex(held_out)
    for split in ("test", "validation", "train"):
        label_name, label_source = ANNOTATIONS[split]
        label_file = annotation_cache / label_name
        metadata_file = annotation_cache / f"{split}-images.csv"
        suffix = "-boxable" if split == "train" else ""
        metadata_url = f"{OPEN_IMAGES}/2018_04/{split}/{split}-images{suffix}-with-rotation.csv"
        _download(label_source, label_file)
        _download(metadata_url, metadata_file)
        for path, url in ((label_file, label_source), (metadata_file, metadata_url)):
            with path.open("rb") as source:
                source_checksums[url] = file_digest(source, "sha256").hexdigest()
        labels = _labels(label_file, include_context=split == "train")
        photos = _photos(metadata_file, split, _choose(labels, split, seed), labels)
        usable = [photo for photo in photos if _photo_key(photo.source_url) not in index.sources]
        accepted = []
        with ThreadPoolExecutor(max_workers=workers) as pool:
            inspected = pool.map(lambda photo: _inspect(photo, cache, existing_images), usable)
            for photo, (path, checksum, fingerprint) in zip(usable, inspected, strict=True):
                if not index.add(photo, fingerprint):
                    continue
                accepted.append(photo)
                local_paths[photo.image_id] = path
                rows.append(
                    asdict(photo) | {"sha256": checksum, "download_url": photo.download_url}
                )
        splits[split] = accepted
        print(
            f"{split}: {len(accepted)} distinct images from {len(photos)} selected IDs", flush=True
        )
    validate_splits(splits)
    report: dict[str, object] = {
        "seed": seed,
        "labels": dict(zip(LABEL_NAMES, LABEL_IDS, strict=True)),
        "label_sources_sha256": source_checksums,
        "reserved_sources": [url for url, _ in held_out if url],
        "records": rows,
    }
    return splits, local_paths, report


def write_manifest(path: Path, manifest: dict[str, object]) -> str:
    """Write portable split provenance and return its exact SHA-256."""
    serialized = (
        json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    ).encode()
    with TemporaryDirectory(dir=path.parent) as folder:
        staged = Path(folder) / path.name
        staged.write_bytes(serialized)
        staged.replace(path)
    return sha256(serialized).hexdigest()
