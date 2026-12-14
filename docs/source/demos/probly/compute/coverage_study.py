"""Fit the paired Guitar coverage study and export its fixed example predictions."""

from __future__ import annotations

import argparse
import csv
import json
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from hashlib import sha256
from importlib.metadata import distribution, version
from pathlib import Path
from typing import TYPE_CHECKING, cast
from urllib.request import urlopen

import numpy as np
import torch
from PIL import Image, ImageOps
from probly.decider import categorical_from_mean
from probly.quantification import decompose
from probly.representer import representer
from probly.transformation import (
    cast as cast_predictor,
    subensemble,
)
from torch import nn
from transformers import ViTImageProcessor, ViTModel

from shapiq_games.vision import ViTRegionEncoder

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from numpy.typing import NDArray
    from probly.representation.distribution import (
        CategoricalDistribution,
        CategoricalDistributionSample,
    )
    from torch import Tensor


HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
MODEL_ID = "google/vit-base-patch32-384"
MODEL_REVISION = "d285164d04ed60526ea1b462ba8cc7afbe53a31b"
DEMO_IMAGE_ID = "45bf6f80b9b1ed9b"
PAIR_SEEDS = (17, 29, 53)
N_HEADS = 3
MAX_EPOCHS = 60
PATIENCE = 10
LEARNING_RATE = 0.001
WEIGHT_DECAY = 0.01
TRAIN_BATCH = 32
FEATURE_BATCH = 16
OPEN_IMAGES = "https://open-images-dataset.s3.amazonaws.com"
CONDITIONS = ("limited", "covered")
CONTROL_CONTEXTS = {"accordion", "banjo", "drum", "harp", "piano", "wind"}
TEST_ROLES = ("test_ordinary", "test_hard")
ROLES = {
    "train_common": "train",
    "train_limited": "train",
    "train_covered": "train",
    "validation": "validation",
    "test_ordinary": "test",
    "test_hard": "test",
}


@dataclass(frozen=True)
class Photo:
    """A fixed Open Images row and its reviewed or annotated role."""

    image_id: str
    split: str
    role: str
    target: int
    context: str
    rotation: int
    sha256: str
    source_url: str
    license_url: str
    author: str
    title: str

    @property
    def download_url(self) -> str:
        """Return the public URL for the exact bytes recorded in the manifest."""
        return f"{OPEN_IMAGES}/{self.split}/{self.image_id}.jpg"


class CLSBackbone(nn.Module):
    """Expose the same frozen class-token features that ViTRegionEncoder caches."""

    def __init__(self, backbone: ViTModel) -> None:
        """Use the same supplied ViT for full-image and cached feature prediction."""
        super().__init__()
        self.backbone = backbone

    def forward(self, image: Tensor) -> Tensor:
        """Extract the last, normalized class-token row per image."""
        return cast("Tensor", self.backbone(pixel_values=image).last_hidden_state[:, 0])


def read_photos(path: Path) -> list[Photo]:
    """Read the fixed splits and ensure that only matched negative rows differ."""
    with path.open(newline="", encoding="utf-8") as file:
        photos = [
            Photo(
                row["image_id"],
                row["split"],
                row["role"],
                int(row["target"]),
                row["context"],
                int(row["rotation"]),
                row["sha256"],
                row["source_url"],
                row["license_url"],
                row["author"],
                row["title"],
            )
            for row in csv.DictReader(file)
        ]
    if {photo.role for photo in photos} != set(ROLES):
        msg = "The manifest must include every training, validation and test group."
        raise ValueError(msg)
    for photo in photos:
        if (
            re.fullmatch(r"[a-f\d]{16}", photo.image_id) is None
            or ROLES.get(photo.role) != photo.split
            or photo.target not in (0, 1)
            or re.fullmatch(r"[a-f\d]{64}", photo.sha256) is None
        ):
            msg = f"Invalid manifest row for {photo.image_id}."
            raise ValueError(msg)
    if len({photo.image_id for photo in photos}) != len(photos):
        msg = "The manifest must keep photo identities disjoint."
        raise ValueError(msg)
    if len({photo.source_url for photo in photos}) != len(photos):
        msg = "The manifest must keep original source pages disjoint."
        raise ValueError(msg)
    limited = [photo for photo in photos if photo.role == "train_limited"]
    covered = [photo for photo in photos if photo.role == "train_covered"]
    if (
        not limited
        or len(limited) != len(covered)
        or any(photo.target != 0 for photo in [*limited, *covered])
        or any(photo.context not in CONTROL_CONTEXTS for photo in limited)
        or {photo.context for photo in covered} != {"cello", "violin"}
    ):
        msg = "The two arms must exchange equal counts of confirmed Guitar negatives."
        raise ValueError(msg)
    return photos


def load_photo(photo: Photo, images: Path) -> NDArray[np.uint8]:
    """Download only missing bytes and apply their documented orientation."""
    images.mkdir(parents=True, exist_ok=True)
    path = images / f"{photo.image_id}.jpg"
    if not path.is_file():
        with urlopen(photo.download_url, timeout=30) as response:  # noqa: S310 - fixed HTTPS bucket
            data = response.read()
        if sha256(data).hexdigest() != photo.sha256:
            msg = f"Unexpected download checksum for {photo.image_id}."
            raise ValueError(msg)
        path.write_bytes(data)
    if sha256(path.read_bytes()).hexdigest() != photo.sha256:
        msg = f"Damaged cached image for {photo.image_id}."
        raise ValueError(msg)
    with Image.open(path) as raw:
        orientation = raw.getexif().get(274)
        upright = ImageOps.exif_transpose(raw).convert("RGB")
        if photo.rotation and orientation in (None, 1):
            upright = upright.rotate(photo.rotation, expand=True)
        return np.asarray(upright).copy()


def load_features(
    encoder: ViTRegionEncoder,
    photos: Sequence[Photo],
    cache: Path,
    manifest_digest: str,
    device: str,
) -> Tensor:
    """Encode the manifest rows in bounded batches once for all conditions."""
    identity = (
        f"{manifest_digest}:{MODEL_REVISION}:{device}:{version('torch')}:{version('transformers')}"
    )
    fingerprint = sha256(identity.encode()).hexdigest()[:16]
    feature_path = cache / f"full_{fingerprint}.npy"
    if feature_path.is_file():
        features = np.load(feature_path, allow_pickle=False)
        if (
            features.shape != (len(photos), 768)
            or features.dtype != np.float32
            or not np.isfinite(features).all()
        ):
            msg = f"Invalid cached features at {feature_path}."
            raise ValueError(msg)
        return torch.from_numpy(features)
    images = cache / "images"
    chunks = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        for start in range(0, len(photos), FEATURE_BATCH):
            batch = list(
                pool.map(
                    lambda photo: load_photo(photo, images), photos[start : start + FEATURE_BATCH]
                )
            )
            chunks.append(encoder.encode_images(batch))
            if start % (16 * FEATURE_BATCH) == 0:
                print(
                    f"Encoded {min(start + FEATURE_BATCH, len(photos))}/{len(photos)} photos.",
                    flush=True,
                )
    features = np.concatenate(chunks)
    unpublished_path = feature_path.with_suffix(".pending.npy")
    np.save(unpublished_path, features, allow_pickle=False)
    unpublished_path.replace(feature_path)
    return torch.from_numpy(features)


def fit_head(
    head: nn.Module,
    train: Tensor,
    train_targets: Tensor,
    validation: Tensor,
    validation_targets: Tensor,
    seed: int,
) -> int:
    """Fit one CPU head, stopping against the common validation log loss."""
    optimizer = torch.optim.AdamW(head.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    loss = nn.CrossEntropyLoss()
    best_loss = float("inf")
    best_epoch = 0
    best_state: dict[str, Tensor] = {}
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        for epoch in range(1, MAX_EPOCHS + 1):
            head.train()
            for batch in torch.randperm(len(train)).split(TRAIN_BATCH):
                optimizer.zero_grad()
                loss(head(train[batch]), train_targets[batch]).backward()
                optimizer.step()
            head.eval()
            with torch.no_grad():
                validation_loss = float(loss(head(validation), validation_targets))
            if not np.isfinite(validation_loss):
                msg = f"Validation loss is not finite for seed {seed} at epoch {epoch}."
                raise ValueError(msg)
            if validation_loss < best_loss:
                best_loss = validation_loss
                best_epoch = epoch
                best_state = {
                    name: value.detach().clone() for name, value in head.state_dict().items()
                }
            if epoch >= best_epoch + PATIENCE:
                break
    head.load_state_dict(best_state)
    return best_epoch


def fitted_heads(
    backbone: CLSBackbone,
    features: Tensor,
    targets: Tensor,
    train: Tensor,
    validation: Tensor,
    seed: int,
) -> tuple[list[nn.Module], list[int]]:
    """Fit independent subensemble heads using the frozen backbone's cached outputs."""
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        head = nn.Sequential(
            nn.Linear(features.shape[1], 48), nn.ReLU(), nn.Dropout(0.25), nn.Linear(48, 2)
        )
        members = cast(
            "nn.ModuleList",
            subensemble(backbone, num_heads=N_HEADS, head=head, reset_params=True),
        )
    heads = []
    epochs = []
    for member_index, member in enumerate(members):
        if not isinstance(member, nn.Sequential):
            msg = "Expected a Torch subensemble member with a backbone and head."
            raise TypeError(msg)
        head = member[1]
        epochs.append(
            fit_head(
                head,
                features[train],
                targets[train],
                features[validation],
                targets[validation],
                seed * 100 + member_index,
            )
        )
        heads.append(head.double().cpu().eval())
    return heads, epochs


def predict_sample(heads: Sequence[nn.Module], features: Tensor) -> CategoricalDistributionSample:
    """Build the categorical representation using the public probly representer."""
    predictors = [
        cast_predictor(
            head,
            predictor_type="logit_classifier",  # ty: ignore[unknown-argument]
        )
        for head in heads
    ]
    producer = cast(
        "Callable[[Tensor], CategoricalDistributionSample]", representer(predictors, sample_axis=0)
    )
    with torch.no_grad():
        return producer(features.double())


def evaluate(sample: CategoricalDistributionSample, target: Tensor) -> dict[str, float]:
    """Score one held-out group with proper scores and descriptive uncertainty."""
    distribution = categorical_from_mean(sample)
    probabilities = cast("Tensor", distribution.probabilities)
    # Clip only the log loss at zero. Brier and entropy use the original probabilities.
    actual_probability = probabilities[torch.arange(len(target)), target]
    entropy = decompose(sample, base=None)
    total = cast("Tensor", entropy["total"])
    aleatoric = cast("Tensor", entropy["aleatoric"])
    epistemic = cast("Tensor", entropy["epistemic"])
    torch.testing.assert_close(total, aleatoric + epistemic, atol=1e-12, rtol=1e-12)
    return {
        "log_loss_nats": float(
            -actual_probability.clamp_min(torch.finfo(probabilities.dtype).tiny).log().mean()
        ),
        "brier": float((probabilities[:, 1] - target).square().mean()),
        "guitar_probability": float(probabilities[:, 1].mean()),
        "total_nats": float(total.mean()),
        "aleatoric_nats": float(aleatoric.mean()),
        "epistemic_nats": float(epistemic.mean()),
    }


def train_comparison(
    photos: Sequence[Photo],
    features: Tensor,
    coalition_features: Tensor,
    backbone: CLSBackbone,
    output: Path,
) -> tuple[list[dict[str, object]], dict[str, NDArray[np.float64]]]:
    """Use matched rows, optimizer seeds and validation/test cases in the two arms."""
    target = torch.tensor([photo.target for photo in photos])
    rows = {
        role: torch.tensor([i for i, photo in enumerate(photos) if photo.role == role])
        for role in ROLES
    }
    tests = {
        **{role: rows[role] for role in TEST_ROLES},
        **{
            f"test_{name}": torch.tensor(
                [
                    i
                    for i, photo in enumerate(photos)
                    if photo.role == "test_hard" and photo.context == name
                ]
            )
            for name in ("violin", "cello")
        },
    }
    report: list[dict[str, object]] = []
    predictions: dict[str, NDArray[np.float64]] = {}
    for seed in PAIR_SEEDS:
        for condition in CONDITIONS:
            train = torch.cat((rows["train_common"], rows[f"train_{condition}"]))
            heads, epochs = fitted_heads(
                backbone, features, target, train, rows["validation"], seed
            )
            torch.save(
                [head.state_dict() for head in heads], output / f"heads_{condition}_{seed}.pt"
            )
            scores = {
                name: evaluate(predict_sample(heads, features[subset]), target[subset])
                for name, subset in tests.items()
            }
            if seed == PAIR_SEEDS[0]:
                sample = predict_sample(heads, coalition_features)
                members = cast("CategoricalDistribution", sample.samples)
                probabilities = cast("Tensor", members.probabilities)
                expected_shape = (N_HEADS, len(coalition_features), 2)
                if probabilities.shape != expected_shape or not torch.isfinite(probabilities).all():
                    msg = f"Expected finite head predictions with shape {expected_shape}."
                    raise ValueError(msg)
                predictions[f"{condition}_predictions"] = probabilities[..., 1:].numpy().copy()
            report.append(
                {"seed": seed, "condition": condition, "epochs": epochs, "scores": scores}
            )
            print(f"Seed {seed}, {condition}: {scores['test_hard']}", flush=True)
    return report, predictions


def available_device() -> str:
    """Choose the available accelerator for frozen features."""
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def main() -> None:
    """Recreate local study artifacts from pinned model weights and public photo URLs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=HERE / "coverage_inputs.csv")
    parser.add_argument("--cache", type=Path, default=RESULTS / "coverage-cache")
    parser.add_argument("--output", type=Path, default=RESULTS)
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"), default=available_device())
    args = parser.parse_args()
    torch.set_num_threads(1)
    args.cache.mkdir(parents=True, exist_ok=True)
    args.output.mkdir(parents=True, exist_ok=True)
    photos = read_photos(args.manifest)
    manifest_digest = sha256(args.manifest.read_bytes()).hexdigest()
    example = next((photo for photo in photos if photo.image_id == DEMO_IMAGE_ID), None)
    if (
        example is None
        or example.role != "test_hard"
        or example.context != "violin"
        or example.target != 0
    ):
        msg = "The image demonstration must use a case fixed in the held-out hard split."
        raise ValueError(msg)
    backbone = ViTModel.from_pretrained(MODEL_ID, revision=MODEL_REVISION, add_pooling_layer=False)
    processor = ViTImageProcessor.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
    encoder = ViTRegionEncoder(backbone, processor, device=args.device, batch_size=FEATURE_BATCH)
    features = load_features(encoder, photos, args.cache, manifest_digest, args.device)
    bound = encoder.bind(
        load_photo(example, args.cache / "images"), grid=(3, 3), mask_strategy="remove"
    )
    with Image.open(HERE.parent / "assets" / "violin.png") as original:
        if not np.array_equal(bound.image, np.asarray(original.convert("RGB"))):
            msg = "The held-out violin must match the published 384 x 384 input."
            raise ValueError(msg)
    coalitions = np.array(list(np.ndindex(*(2,) * bound.n_players)), dtype=bool)
    coalition_features = torch.from_numpy(bound(coalitions))
    demo_index = photos.index(example)
    torch.testing.assert_close(coalition_features[-1], features[demo_index], atol=1e-4, rtol=1e-4)
    cls_backbone = CLSBackbone(backbone.cpu().eval())
    trials, predictions = train_comparison(
        photos, features, coalition_features, cls_backbone, args.output
    )
    prediction_path = args.output / "coverage.npz"
    np.savez_compressed(
        prediction_path,
        image=bound.image,
        regions=bound.regions,
        coalitions=coalitions,
        labels=np.array(["Guitar"]),
        limited_predictions=predictions["limited_predictions"],
        covered_predictions=predictions["covered_predictions"],
    )
    metadata = {
        "photo": {**asdict(example), "download_url": example.download_url},
        "sample_seed": PAIR_SEEDS[0],
        "seeds": PAIR_SEEDS,
        "heads_per_seed": N_HEADS,
        "manifest_sha256": manifest_digest,
        "predictions_sha256": sha256(prediction_path.read_bytes()).hexdigest(),
        "photo_license_checked": {
            "date": "2026-12-10",
            "source": "Flickr oEmbed, license ID 4, matches the Open Images source metadata.",
            "display_modification": "Resized to the 384-by-384 RGB model input.",
        },
        "dataset_source": "https://storage.googleapis.com/openimages/web/download_v7.html",
        "selection": {
            "guitar": "Official human-confirmed Guitar positives and negatives from Open Images.",
            "controls": "Verified other-instrument positives and Guitar negatives, checked visually for the named instrument and absence of visible guitars, violins and cellos.",
            "coverage": "Verified violin or cello positives and Guitar negatives, visually checked.",
            "test_hard": "Visually checked verified violin or cello positives and Guitar negatives from the official test split.",
        },
        "label_sources": {
            "train": "https://storage.googleapis.com/openimages/v5/train-annotations-human-imagelabels-boxable.csv",
            "validation": "https://storage.googleapis.com/openimages/v7/oidv7-val-annotations-human-imagelabels.csv",
            "test": "https://storage.googleapis.com/openimages/v7/oidv7-test-annotations-human-imagelabels.csv",
        },
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "device": args.device,
        "probly_source": json.loads(distribution("probly").read_text("direct_url.json") or "{}"),
        "versions": {
            dependency: version(dependency)
            for dependency in ("numpy", "pillow", "probly", "shapiq", "torch", "transformers")
        },
        "counts": {
            role: {
                "positive": sum(photo.role == role and photo.target == 1 for photo in photos),
                "negative": sum(photo.role == role and photo.target == 0 for photo in photos),
            }
            for role in ROLES
        },
        "training": {
            "max_epochs": MAX_EPOCHS,
            "patience": PATIENCE,
            "learning_rate": LEARNING_RATE,
            "weight_decay": WEIGHT_DECAY,
            "batch_size": TRAIN_BATCH,
        },
        "trials": trials,
    }
    (args.output / "study.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
