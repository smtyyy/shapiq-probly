"""Fit and evaluate three heads that predict the four binary labels in the probly demo."""

from __future__ import annotations

import argparse
import inspect
import json
import re
import time
import tomllib
from hashlib import file_digest, sha256
from importlib.metadata import distribution, version
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, cast

import numpy as np
import torch
from capture import checkpoint_fingerprint, make_head, predict
from open_images_training import (
    LABEL_IDS,
    LABEL_NAMES,
    Photo,
    PhotoIndex,
    load_photo,
    photo_fingerprint,
    prepare_splits,
    validate_splits,
    write_manifest,
)
from probly.decider import categorical_from_mean
from probly.representation.distribution import create_categorical_distribution
from probly.representation.sample import create_sample
from probly.transformation import ensemble
from sklearn.metrics import average_precision_score
from torch import nn
from torch.nn.functional import binary_cross_entropy_with_logits
from torch.utils.data import DataLoader, TensorDataset

from shapiq_games.vision import ViTRegionEncoder

if TYPE_CHECKING:
    from collections.abc import Sequence
    from typing import TypedDict

    from numpy.typing import NDArray
    from probly.representation.distribution import CategoricalDistributionSample
    from torch import Tensor

    class Checkpoint(TypedDict):
        """The selected model state and validation trace for one head."""

        state: dict[str, Tensor]
        best_epoch: int
        validation_loss: list[float]


HERE = Path(__file__).resolve().parent
MODEL_ID = "google/vit-base-patch32-384"
MODEL_REVISION = "d285164d04ed60526ea1b462ba8cc7afbe53a31b"
HIDDEN_SIZE = 128
DROPOUT = 0.3
HEAD_SEEDS = (0, 1, 2)
MC_SEED = 17
MC_SAMPLES = 32
LEARNING_RATE = 0.001
WEIGHT_DECAY = 0.0001
TRAIN_BATCH = 64
TRAIN_EPOCHS = 30
PATIENCE = 5
FEATURE_BATCH = 16
SEED = 0


def masked_loss(logits: Tensor, targets: Tensor) -> Tensor:
    """Average binary cross entropy over confirmed target entries only."""
    known = (targets == 0) | (targets == 1)
    return binary_cross_entropy_with_logits(
        logits[known], targets[known], reduction="sum"
    ) / known.sum().clamp_min(1)


def fit_head(
    training: tuple[Tensor, Tensor], validation: tuple[Tensor, Tensor], seed: int
) -> Checkpoint:
    """Fit one independent seeded head and retain its lowest validation-loss epoch."""
    features, targets = training
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        head = make_head(HIDDEN_SIZE, DROPOUT, len(LABEL_NAMES))
        loader = DataLoader(
            TensorDataset(features, targets),
            batch_size=TRAIN_BATCH,
            shuffle=True,
            generator=torch.Generator().manual_seed(seed),
        )
        optimizer = torch.optim.AdamW(
            head.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
        )
        best_loss = float("inf")
        best_epoch = 0
        state = {}
        history = []
        for epoch in range(1, TRAIN_EPOCHS + 1):
            head.train()
            for batch, target in loader:
                optimizer.zero_grad(set_to_none=True)
                masked_loss(head(batch)[..., 1], target).backward()
                optimizer.step()
            head.eval()
            with torch.inference_mode():
                loss = float(masked_loss(head(validation[0])[..., 1], validation[1]))
            if not np.isfinite(loss):
                msg = f"Head {seed} produced a non-finite validation loss."
                raise ValueError(msg)
            history.append(loss)
            if loss < best_loss:
                best_loss = loss
                best_epoch = epoch
                state = {key: value.detach().clone() for key, value in head.state_dict().items()}
            if epoch - best_epoch >= PATIENCE:
                break
    print(f"Head seed {seed}: best epoch {best_epoch}, validation loss {best_loss:.5f}", flush=True)
    return {"state": state, "best_epoch": best_epoch, "validation_loss": history}


def _mean_marginals(member_probabilities: NDArray[np.float64]) -> NDArray[np.float64]:
    sample = create_sample(
        [
            create_categorical_distribution(np.stack((1 - member, member), axis=-1))
            for member in member_probabilities
        ],
        sample_axis=0,
    )
    categorical = cast("CategoricalDistributionSample", sample)
    return np.asarray(categorical_from_mean(categorical).probabilities)[..., 1]


def held_out_metrics(
    heads: nn.ModuleList, features: Tensor, targets: Tensor
) -> list[dict[str, str | int | float]]:
    """Summarize proper scores and average precision on the independent test split."""
    ensemble_members, dropout_members = predict(
        heads, features.numpy(), seed=MC_SEED, draws=MC_SAMPLES
    )
    truth = targets.numpy()
    rows = []
    for method, members in (("ensemble", ensemble_members), ("mc_dropout", dropout_members)):
        if members.shape[1:] != truth.shape or not (
            np.isfinite(members).all() and ((members >= 0) & (members <= 1)).all()
        ):
            msg = f"Invalid held-out categorical predictions for {method}."
            raise ValueError(msg)
        prediction = _mean_marginals(members)
        for index, name in enumerate(LABEL_NAMES):
            verified = truth[:, index] >= 0
            actual = truth[verified, index]
            probability = prediction[verified, index]
            correct_outcomes = np.where(actual == 1, probability, 1 - probability)
            positive = int(actual.sum())
            rows.append(
                {
                    "method": method,
                    "label": name,
                    "positive": positive,
                    "negative": len(actual) - positive,
                    "unknown": int((~verified).sum()),
                    "log_loss_nats": float(
                        -np.log(np.clip(correct_outcomes, np.finfo(float).eps, 1)).mean()
                    ),
                    "brier": float(np.mean((probability - actual) ** 2)),
                    "average_precision": float(average_precision_score(actual, probability)),
                }
            )
    return rows


def _automatic_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def _encoder(device: str, example: NDArray[np.uint8]) -> ViTRegionEncoder:
    encoder = ViTRegionEncoder.from_pretrained(
        MODEL_ID, revision=MODEL_REVISION, device=device, batch_size=FEATURE_BATCH
    )
    features = encoder.encode_images([example])
    if features.shape != (1, 768) or not np.isfinite(features).all():
        msg = "Expected one finite 768-dimensional ViT feature row."
        raise ValueError(msg)
    return encoder


def _features(
    output: Path,
    photos: Sequence[Photo],
    paths: dict[str, Path],
    manifest_digest: str,
    requested_device: str,
) -> tuple[Tensor, str]:
    device = _automatic_device() if requested_device == "auto" else requested_device
    example = load_photo(paths[photos[0].image_id], photos[0].rotation)
    try:
        encoder = _encoder(device, example)
    except RuntimeError as error:
        if requested_device != "auto" or device == "cpu":
            raise
        print(f"Automatic feature device {device} failed ({error}). Using CPU.", flush=True)
        device = "cpu"
        encoder = _encoder(device, example)
    identity = {
        "manifest": manifest_digest,
        "model": MODEL_ID,
        "revision": MODEL_REVISION,
        "implementation_sha256": sha256(inspect.getsource(ViTRegionEncoder).encode()).hexdigest(),
        "device": device,
        "batch_size": FEATURE_BATCH,
        "threads": torch.get_num_threads(),
        "versions": {name: version(name) for name in ("torch", "transformers", "numpy", "Pillow")},
    }
    key = sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:20]
    path = output / f"full-images-{key}.npy"
    if path.is_file():
        features = np.load(path, allow_pickle=False)
        print(f"Reused {len(features)} {device} image feature rows", flush=True)
    else:
        started = time.perf_counter()
        batches = []
        for start in range(0, len(photos), FEATURE_BATCH):
            images = [
                load_photo(paths[photo.image_id], photo.rotation)
                for photo in photos[start : start + FEATURE_BATCH]
            ]
            batches.append(encoder.encode_images(images))
            if start % (16 * FEATURE_BATCH) == 0:
                print(
                    f"{device} ViT features: {min(start + FEATURE_BATCH, len(photos))}/{len(photos)}",
                    flush=True,
                )
        features = np.concatenate(batches)
        with TemporaryDirectory(dir=path.parent) as folder:
            staged = Path(folder) / path.name
            np.save(staged, features, allow_pickle=False)
            staged.replace(path)
        print(
            f"Encoded {len(features)} images in {time.perf_counter() - started:.1f} s", flush=True
        )
    if (
        features.shape != (len(photos), 768)
        or features.dtype != np.float32
        or not np.isfinite(features).all()
    ):
        msg = f"Invalid cached ViT features from {path}."
        raise ValueError(msg)
    return torch.from_numpy(features), device


def _load_prepared(
    manifest_path: Path,
    cache: Path,
    prior_images: Path | None,
    held_out: Sequence[tuple[str, Path]],
) -> tuple[dict[str, list[Photo]], dict[str, Path], str]:
    data = manifest_path.read_bytes()
    manifest = json.loads(data)
    expected_labels = dict(zip(LABEL_NAMES, LABEL_IDS, strict=True))
    if manifest["labels"] != expected_labels or manifest["seed"] != SEED:
        msg = "Prepared dataset labels or seed differ from the documented four-label run."
        raise ValueError(msg)
    splits: dict[str, list[Photo]] = {split: [] for split in ("train", "validation", "test")}
    paths: dict[str, Path] = {}
    index = PhotoIndex(held_out)
    if manifest["reserved_sources"] != [url for url, _ in held_out if url]:
        msg = "The prepared manifest did not reserve the current demonstration images."
        raise ValueError(msg)
    for row in manifest["records"]:
        if (
            row["split"] not in splits
            or re.fullmatch(r"[a-f0-9]{16}", row["image_id"]) is None
            or len(row["targets"]) != len(LABEL_NAMES)
            or len(row["hard_negatives"]) != len(LABEL_NAMES)
            or not set(row["targets"]) <= {-1, 0, 1}
        ):
            msg = "Invalid split, photo ID or label data in the prepared manifest."
            raise ValueError(msg)
        photo = Photo(
            row["image_id"],
            row["split"],
            tuple(row["targets"]),
            tuple(row["hard_negatives"]),
            row["source_url"],
            row["license_url"],
            row["author"],
            row["rotation"],
            row["original_md5"],
        )
        previous = (
            None if prior_images is None else prior_images / photo.split / f"{photo.image_id}.jpg"
        )
        local = previous if previous is not None and previous.is_file() else photo.path(cache)
        with local.open("rb") as source:
            if file_digest(source, "sha256").hexdigest() != row["sha256"]:
                msg = f"Prepared image bytes differ from the manifest for {photo.image_id}."
                raise ValueError(msg)
        if not index.add(photo, photo_fingerprint(load_photo(local, photo.rotation))):
            msg = f"Prepared image {photo.image_id} overlaps a reserved or earlier photo."
            raise ValueError(msg)
        splits[photo.split].append(photo)
        paths[photo.image_id] = local
    validate_splits(splits)
    return splits, paths, write_manifest(cache / "training-data.json", manifest)


def _reserved_scenes() -> list[tuple[str, Path]]:
    config = tomllib.loads((HERE / "scenes.toml").read_text(encoding="utf-8"))
    assets = HERE.parent / "assets"
    reserved = [(scene["source"], assets / scene["image"]) for scene in config["scenes"].values()]
    study = json.loads((assets / "coverage-study.json").read_text(encoding="utf-8"))
    if sha256((HERE / "coverage_inputs.csv").read_bytes()).hexdigest() != study["manifest_sha256"]:
        msg = "The coverage manifest and the published violin study must match."
        raise ValueError(msg)
    reserved.append((study["photo"]["source_url"], assets / "violin.png"))
    return reserved


def _split_counts(splits: dict[str, list[Photo]]) -> dict[str, dict[str, dict[str, int]]]:
    return {
        split: {
            name: {
                "positive": sum(photo.targets[index] == 1 for photo in photos),
                "negative": sum(photo.targets[index] == 0 for photo in photos),
                "unknown": sum(photo.targets[index] == -1 for photo in photos),
                "hard_negative": sum(photo.hard_negatives[index] for photo in photos),
            }
            for index, name in enumerate(LABEL_NAMES)
        }
        for split, photos in splits.items()
    }


def main() -> None:
    """Recreate the fitted heads and held-out data report from documented sources."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "results")
    parser.add_argument(
        "--annotations", type=Path, help="Optional existing official annotation cache"
    )
    parser.add_argument(
        "--reuse-images", type=Path, help="Optional folder organized as SPLIT/ID.jpg"
    )
    parser.add_argument(
        "--prepared-data", type=Path, help="An earlier training-data.json with cached images"
    )
    parser.add_argument("--device", default="auto", choices=("auto", "cuda", "mps", "cpu"))
    parser.add_argument("--cpu-threads", type=int, default=1)
    parser.add_argument("--workers", type=int, default=20)
    args = parser.parse_args()
    if args.cpu_threads < 1 or args.workers < 1:
        parser.error("Use positive numbers for CPU threads and download workers.")
    torch.set_num_threads(args.cpu_threads)
    args.output.mkdir(parents=True, exist_ok=True)
    if args.prepared_data is None:
        splits, paths, data_manifest = prepare_splits(
            args.output,
            seed=SEED,
            held_out=_reserved_scenes(),
            annotations=args.annotations,
            existing_images=args.reuse_images,
            workers=args.workers,
        )
        manifest_digest = write_manifest(args.output / "training-data.json", data_manifest)
    else:
        splits, paths, manifest_digest = _load_prepared(
            args.prepared_data, args.output, args.reuse_images, _reserved_scenes()
        )

    split_names = ("train", "validation", "test")
    photos = [photo for name in split_names for photo in splits[name]]
    features, device = _features(args.output, photos, paths, manifest_digest, args.device)
    targets = torch.tensor([photo.targets for photo in photos], dtype=torch.float32)
    sizes = [len(splits[split]) for split in split_names]
    train, validation, test = zip(features.split(sizes), targets.split(sizes), strict=True)
    checkpoints = [fit_head(train, validation, seed) for seed in HEAD_SEEDS]
    heads = cast(
        "nn.ModuleList",
        ensemble(
            make_head(HIDDEN_SIZE, DROPOUT, len(LABEL_NAMES)),
            num_members=len(HEAD_SEEDS),
            reset_params=False,
            # probly's backend dispatcher adds predictor_type at runtime.
            predictor_type="logit_classifier",  # ty: ignore[unknown-argument]
        ),
    )
    for head, checkpoint in zip(heads, checkpoints, strict=True):
        head.load_state_dict(checkpoint["state"])
    heads.double().eval()
    fingerprint = checkpoint_fingerprint(heads)
    manifest = {
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "labels": list(LABEL_NAMES),
        "hidden_size": HIDDEN_SIZE,
        "dropout": DROPOUT,
        "head_seeds": list(HEAD_SEEDS),
        "mc_seed": MC_SEED,
        "mc_samples": MC_SAMPLES,
        "seed": SEED,
        "training_manifest_sha256": manifest_digest,
        "head_fingerprint": fingerprint,
    }
    output = args.output / "heads-four-label.pt"
    with TemporaryDirectory(dir=args.output) as folder:
        staged = Path(folder) / output.name
        torch.save({"manifest": manifest, "checkpoints": checkpoints}, staged)
        staged.replace(output)
    print(f"Fitted checkpoint {output}: {fingerprint}", flush=True)
    metrics = held_out_metrics(heads, *test)
    direct_url = distribution("probly").read_text("direct_url.json")
    report = manifest | {
        "best_epochs": [checkpoint["best_epoch"] for checkpoint in checkpoints],
        "counts": _split_counts(splits),
        "held_out_metrics": metrics,
        "feature_device": device,
        "cpu_threads": torch.get_num_threads(),
        "versions": {
            name: version(name)
            for name in ("torch", "transformers", "numpy", "Pillow", "probly", "shapiq")
        },
        "probly_source": json.loads(direct_url) if direct_url is not None else None,
    }
    write_manifest(args.output / "training-report.json", report)
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
