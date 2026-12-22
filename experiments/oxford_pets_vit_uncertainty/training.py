"""Train Oxford heads with two coverage levels on a shared frozen ViT."""

from __future__ import annotations

import hashlib
import inspect
import platform
import time
import warnings
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from typing import TYPE_CHECKING, Literal, Protocol, cast

import numpy as np
import torch
from experiments._shared.oxford import OxfordTraining, prepare_data, train_head
from experiments._shared.runtime import (
    RuntimeInfo,
    available_feature_backends,
    digest,
    known_backend_failure,
    package_versions,
    select_feature_device,
)
from experiments._shared.torch_cache import load_or_compute
from probly.decider import categorical_from_mean
from probly.representer import representer
from probly.transformation import ensemble
from torch import nn

from shapiq_games.probly import torch_cpu_context
from shapiq_games.vision import ViTRegionEncoder

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from experiments._shared.oxford import (
        PreparedData,
        Split,
        TensorRepresenter,
    )
    from experiments._shared.runtime import HeadCheckpoint
    from numpy.typing import NDArray


Mode = Literal["blur", "mask", "remove"]
MODES: tuple[Mode, ...] = ("blur", "mask", "remove")


@dataclass(frozen=True)
class Config(OxfordTraining):
    """Fixed scientific choices and independently adjustable evaluation resources."""

    model_id: str = "google/vit-base-patch32-384"
    model_revision: str = "d285164d04ed60526ea1b462ba8cc7afbe53a31b"
    n_images: int = 3
    quality_images: int = 12
    quality_seed: int = 17
    coalition_seed: int = 23
    quality_draws: int = 3
    grid: tuple[int, int] = (3, 3)
    feature_device: str = "auto"
    feature_batch_size: int = 16
    budgets: tuple[int, ...] = (64, 128, 256, 512)
    benchmark_seeds: tuple[int, ...] = tuple(range(20))
    modes: tuple[Mode, ...] = MODES
    scarce_per_breed: int = 20
    mc_samples: int = 16
    mc_seed: int = 17

    def __post_init__(self) -> None:
        if (
            not self.modes
            or len(set(self.modes)) != len(self.modes)
            or not set(self.modes) <= set(MODES)
        ):
            msg = "Choose one or more distinct masking modes from blur, mask and remove."
            raise ValueError(msg)
        if self.scarce_per_breed < 1 or self.mc_samples < 2:
            msg = "Request at least one training image per breed and two MC draws."
            raise ValueError(msg)
        if not self.benchmark_seeds or len(set(self.benchmark_seeds)) != len(self.benchmark_seeds):
            msg = "Benchmark seeds must be nonempty and distinct."
            raise ValueError(msg)
        if len(set(self.head_seeds)) != len(self.head_seeds) or len(self.head_seeds) < 2:
            msg = "Supply at least two distinct head seeds."
            raise ValueError(msg)
        players = self.grid[0] * self.grid[1]
        if (
            any(
                isinstance(size, bool) or not isinstance(size, int) or size < 1
                for size in self.grid
            )
            or not 2 <= players <= 9
        ):
            msg = "The exact Oxford experiment supports between two and nine grid players."
            raise ValueError(msg)
        if self.quality_draws < 1 or self.feature_batch_size < 1:
            msg = "quality_draws and feature_batch_size must be positive."
            raise ValueError(msg)
        if not self.budgets or any(not 1 <= budget <= 2**players for budget in self.budgets):
            msg = "Benchmark budgets must be positive and no larger than the exact coalition count."
            raise ValueError(msg)


@dataclass
class FittedHeads:
    """One fixed public probly ensemble, selected checkpoints, and its content identity."""

    model: nn.ModuleList
    representer: TensorRepresenter
    checkpoints: list[HeadCheckpoint]
    fingerprint: str
    loaded_from_cache: bool


class _TorchEnsemble(Protocol):
    def __call__(
        self,
        base: nn.Sequential,
        *,
        num_members: int,
        reset_params: bool,
        predictor_type: Literal["logit_classifier"],
    ) -> nn.ModuleList: ...


_ensemble = cast("_TorchEnsemble", ensemble)


def oxford_data(
    topic: Path, config: Config, *, data_root: Path | None = None, download: bool = True
) -> PreparedData:
    """Reuse official split IDs and the established stratified 80/20 train/validation split."""
    return prepare_data(topic, config, data_root=data_root, download=download)


def select_test_images(data: PreparedData, config: Config) -> tuple[list[int], list[int]]:
    """Fix disjoint explanation and quality cohorts using labels and seeds before fitting."""
    labels = data["labels"]["test"].numpy()
    rng = np.random.default_rng(config.seed)
    candidates = [
        int(rng.choice(np.flatnonzero(labels == breed)))
        for breed in rng.permutation(len(data["classes"]))
    ]
    if not 1 <= config.n_images <= len(candidates):
        msg = "n_images must select between one image and one image per breed."
        raise ValueError(msg)
    selected = candidates[: config.n_images]
    remaining = np.setdiff1d(np.arange(len(labels)), selected)
    if not 1 <= config.quality_images <= len(remaining):
        msg = "quality_images must fit within the separate held-out test pool."
        raise ValueError(msg)
    quality = np.random.default_rng(config.quality_seed).choice(
        remaining, size=config.quality_images, replace=False
    )
    return selected, [int(index) for index in quality]


def source_image(data: PreparedData, split: Split, index: int) -> NDArray[np.uint8]:
    """Read an RGB source image; the public ViT encoder owns all spatial preprocessing."""
    image = data["datasets"][split][index][0]
    return np.asarray(image.convert("RGB"), dtype=np.uint8)


def load_vit(config: Config) -> tuple[ViTRegionEncoder, RuntimeInfo]:
    """Load a pinned encoder and verify an actual forward on the selected available backend."""
    requested = config.feature_device
    device = select_feature_device(requested)
    fallback = None

    def load(backend: str) -> ViTRegionEncoder:
        encoder = ViTRegionEncoder.from_pretrained(
            config.model_id,
            revision=config.model_revision,
            device=backend,
            batch_size=config.feature_batch_size,
        )
        probe = encoder.encode_images(
            np.zeros((config.feature_batch_size, 384, 384, 3), dtype=np.uint8)
        )
        if probe.dtype != np.float32 or not np.isfinite(probe).all():
            msg = "The ViT readiness probe must return finite float32 features."
            raise ValueError(msg)
        return encoder

    try:
        encoder = load(device)
    except RuntimeError as error:
        if requested != "auto" or device == "cpu" or not known_backend_failure(error, device):
            raise
        fallback = f"{device}: {type(error).__name__}: {error}"
        warnings.warn(
            f"ViT auto readiness failed; using CPU. {fallback}", RuntimeWarning, stacklevel=2
        )
        device = "cpu"
        encoder = load(device)
    return encoder, RuntimeInfo(
        requested_device=requested,
        device=device,
        available_backends=available_feature_backends(),
        platform=platform.platform(),
        thread_count=torch.get_num_threads(),
        feature_batch_size=config.feature_batch_size,
        encoder_dtype="float32",
        training_device="cpu",
        training_dtype="float32",
        head_inference_device="cpu",
        head_inference_dtype="float64",
        fallback_reason=fallback,
    )


def encoder_identity(config: Config, runtime: RuntimeInfo) -> dict[str, object]:
    """Identify the fixed checkpoint, canonical geometry, and actual numerical feature path."""
    return {
        "feature_algorithm_sha256": hashlib.sha256(
            Path(inspect.getfile(ViTRegionEncoder)).read_bytes()
        ).hexdigest(),
        "model_id": config.model_id,
        "revision": config.model_revision,
        "canonical_size": [384, 384],
        "grid": list(config.grid),
        "device": runtime.device,
        "dtype": runtime.encoder_dtype,
        "batch_size": runtime.feature_batch_size,
        "threads": runtime.thread_count,
        "versions": {
            name: version(name) for name in ("torch", "transformers", "Pillow", "numpy", "shapiq")
        },
    }


def split_features(
    topic: Path,
    data: PreparedData,
    encoder: ViTRegionEncoder,
    split: Split,
    config: Config,
    runtime: RuntimeInfo,
    *,
    indices: Sequence[int] | None = None,
) -> torch.Tensor:
    """Cache full-image features once, independently of every head and masking strategy."""
    selected = list(range(len(data["datasets"][split]))) if indices is None else list(indices)
    manifest = {
        "schema": 1,
        "encoder": encoder_identity(config, runtime),
        "split": split,
        "image_ids": [data["identities"][split][index] for index in selected],
        "classes": data["classes"],
    }

    def compute() -> Mapping[str, object]:
        started = time.perf_counter()
        batches = []
        for start in range(0, len(selected), config.feature_batch_size):
            images = [
                source_image(data, split, index)
                for index in selected[start : start + config.feature_batch_size]
            ]
            batches.append(torch.from_numpy(encoder.encode_images(images)))
        print(f"{split}: full-image encoder time {time.perf_counter() - started:.1f} s")
        return {"features": torch.cat(batches)}

    payload, loaded = load_or_compute(
        topic / "outputs" / f"{split}_vit_features.pt", manifest, compute
    )
    features = payload["features"]
    if (
        not isinstance(features, torch.Tensor)
        or features.ndim != 2
        or features.shape[0] != len(selected)
        or features.dtype != torch.float32
        or not torch.isfinite(features).all()
    ):
        msg = f"Invalid {split} ViT feature cache."
        raise ValueError(msg)
    print(f"{split} features: {tuple(features.shape)}, cache={loaded}")
    return features


type Coverage = Literal["full", "scarce"]
COVERAGES: tuple[Coverage, ...] = ("full", "scarce")


def training_indices(data: PreparedData, config: Config, coverage: Coverage) -> torch.Tensor:
    """Subsample training rows only, preserving the original validation cohort and ordering."""
    train = data["train"]
    if coverage == "full":
        return train
    if coverage != "scarce":
        msg = f"Unknown training coverage {coverage!r}."
        raise ValueError(msg)
    labels = data["labels"]["trainval"][train]
    rng = np.random.default_rng(config.seed)
    positions = []
    for breed in range(len(data["classes"])):
        available = np.flatnonzero(labels.numpy() == breed)
        if len(available) < config.scarce_per_breed:
            msg = f"Breed {breed} has fewer than {config.scarce_per_breed} training examples."
            raise ValueError(msg)
        positions.extend(rng.choice(available, config.scarce_per_breed, replace=False))
    return train[sorted(positions)]


def fit_heads(
    topic: Path,
    data: PreparedData,
    features: torch.Tensor,
    config: Config,
    *,
    coverage: Coverage = "full",
) -> FittedHeads:
    """Fit three independently initialized public probly ensemble members on train/val only."""
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(config.seed)
        model = _ensemble(
            nn.Sequential(
                nn.Dropout(config.dropout), nn.Linear(features.shape[1], len(data["classes"]))
            ),
            num_members=len(config.head_seeds),
            reset_params=True,
            predictor_type="logit_classifier",
        )
    train = training_indices(data, config, coverage)
    train_ids = [data["identities"]["trainval"][i] for i in train.tolist()]
    validation_ids = [data["identities"]["trainval"][i] for i in data["validation"].tolist()]
    manifest = {
        "schema": 2,
        "coverage": coverage,
        "training_implementation": digest(
            inspect.getsource(train_head) + inspect.getsource(fit_heads)
        ),
        "train_labels": digest(data["labels"]["trainval"][train]),
        "validation_labels": digest(data["labels"]["trainval"][data["validation"]]),
        "head": {
            "feature_dim": features.shape[1],
            "classes": data["classes"],
            "dropout": config.dropout,
            "initialization_seed": config.seed,
            "training_seeds": list(config.head_seeds),
            "batch_size": config.batch_size,
            "max_epochs": config.max_epochs,
            "patience": config.patience,
            "learning_rate": config.learning_rate,
            "weight_decay": config.weight_decay,
        },
        "train_ids": train_ids,
        "validation_ids": validation_ids,
        "feature_digest": digest(features[torch.cat([train, data["validation"]])]),
        "versions": {
            name: value
            for name, value in package_versions().items()
            if name in ("torch", "probly", "probly_source")
        },
    }

    def compute() -> Mapping[str, object]:
        checkpoints = []
        for member, seed in zip(model, config.head_seeds, strict=True):
            if not isinstance(member, nn.Sequential):
                msg = "probly's Torch ensemble must contain Sequential classifier heads."
                raise TypeError(msg)
            checkpoints.append(
                train_head(
                    member,
                    features,
                    data["labels"]["trainval"],
                    train,
                    data["validation"],
                    seed,
                    config,
                )
            )
        return {"checkpoints": checkpoints}

    payload, loaded = load_or_compute(
        topic / "models" / f"vit_heads_{coverage}.pt", manifest, compute
    )
    checkpoints = cast("list[HeadCheckpoint]", payload["checkpoints"])
    fingerprint = hashlib.sha256()
    for member, checkpoint in zip(model, checkpoints, strict=True):
        member.load_state_dict(checkpoint["state"])
        for name, tensor in sorted(checkpoint["state"].items()):
            fingerprint.update(name.encode())
            fingerprint.update(digest(tensor).encode())
    model.cpu().double().eval()
    rep = cast("TensorRepresenter", representer(model, sample_axis=0))
    print(
        "Selected validation epochs:",
        [checkpoint["best_epoch"] for checkpoint in checkpoints],
        "cache=",
        loaded,
    )
    return FittedHeads(model, rep, checkpoints, fingerprint.hexdigest(), loaded)


def mean_probabilities(heads: FittedHeads, features: torch.Tensor) -> NDArray[np.float64]:
    """Use probly's semantic mean-distribution decider rather than guessing member axes."""
    batches = []
    with torch_cpu_context(heads.model)(0):
        for batch in features.split(256):
            distribution = categorical_from_mean(heads.representer.represent(batch.double()))
            batches.append(np.asarray(distribution.probabilities, dtype=np.float64))
    probabilities = np.concatenate(batches)
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0, atol=1e-10)
    return probabilities
