"""Frozen ViT features and masked-label training for two presence predictions."""

from __future__ import annotations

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
from probly.quantification import decompose
from probly.representation.distribution import (
    CategoricalDistribution,
    CategoricalDistributionSample,
    create_categorical_distribution,
)
from probly.representation.sample import create_sample
from probly.representer import Sampler, representer
from probly.transformation import ensemble
from torch import nn
from torch.nn.functional import binary_cross_entropy_with_logits
from torch.utils.data import DataLoader, TensorDataset
from transformers import ViTForImageClassification, ViTImageProcessor

from shapiq_games.probly import torch_cpu_context
from shapiq_games.vision import ViTRegionEncoder

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from experiments._shared.runtime import HeadCheckpoint
    from numpy.typing import ArrayLike, NDArray


type RGBImage = NDArray[np.uint8]
type Method = Literal["ensemble", "mc_dropout"]


@dataclass(frozen=True)
class Config:
    """Scientific and runtime settings for a paired ViT-head experiment."""

    model_id: str = "google/vit-base-patch32-384"
    model_revision: str = "d285164d04ed60526ea1b462ba8cc7afbe53a31b"
    feature_device: str = "auto"
    feature_batch_size: int = 16
    seed: int = 0
    head_seeds: tuple[int, ...] = (0, 1, 2)
    mc_seed: int = 17
    mc_samples: int = 32
    hidden_size: int = 128
    dropout: float = 0.3
    batch_size: int = 64
    max_epochs: int = 30
    patience: int = 5
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4

    def __post_init__(self) -> None:
        """Reject invalid settings before loading checkpoint weights or fitting heads."""
        if len(self.head_seeds) < 2 or len(set(self.head_seeds)) != len(self.head_seeds):
            msg = "Supply at least two distinct head seeds."
            raise ValueError(msg)
        if min(self.seed, self.mc_seed, *self.head_seeds) < 0:
            msg = "Seeds must be nonnegative."
            raise ValueError(msg)
        if (
            min(
                self.feature_batch_size,
                self.mc_samples,
                self.hidden_size,
                self.batch_size,
                self.max_epochs,
                self.patience,
            )
            < 1
            or not 0 < self.dropout < 1
        ):
            msg = "Batch sizes, sample count, dimensions and epochs must be positive, with dropout in (0, 1)."
            raise ValueError(msg)
        if not np.isfinite(self.learning_rate) or self.learning_rate <= 0:
            msg = "Learning rate must be finite and positive."
            raise ValueError(msg)
        if not np.isfinite(self.weight_decay) or self.weight_decay < 0:
            msg = "Weight decay must be finite and nonnegative."
            raise ValueError(msg)


@dataclass(frozen=True)
class LoadedEncoder:
    """One frozen backbone, its original classifier, and actual runtime settings."""

    encoder: ViTRegionEncoder
    runtime: RuntimeInfo
    native_model: ViTForImageClassification
    processor: ViTImageProcessor


class _TensorRepresenter(Protocol):
    def __call__(self, features: torch.Tensor) -> object: ...


class _EnsembleFactory(Protocol):
    def __call__(
        self,
        head: nn.Sequential,
        *,
        num_members: int,
        reset_params: bool,
        predictor_type: Literal["logit_classifier"],
    ) -> nn.ModuleList: ...


@dataclass(frozen=True)
class FittedHeads:
    """CPU ensemble whose first trained member also serves as the MC Dropout predictor."""

    model: nn.ModuleList
    representer: _TensorRepresenter
    checkpoints: tuple[HeadCheckpoint, ...]
    fingerprint: str
    loaded_from_cache: bool
    n_labels: int
    train_ids: tuple[str, ...]
    validation_ids: tuple[str, ...]


def _load_backbone(
    config: Config, device: str
) -> tuple[ViTRegionEncoder, ViTForImageClassification, ViTImageProcessor]:
    processor = ViTImageProcessor.from_pretrained(config.model_id, revision=config.model_revision)
    native = ViTForImageClassification.from_pretrained(
        config.model_id, revision=config.model_revision
    )
    native.eval().requires_grad_(requires_grad=False)
    encoder = ViTRegionEncoder(
        native.vit, processor, device=device, batch_size=config.feature_batch_size
    )
    native.classifier.to(device=device, dtype=torch.float32)
    probe = encoder.encode_images(
        np.zeros((config.feature_batch_size, 384, 384, 3), dtype=np.uint8)
    )
    if probe.dtype != np.float32 or not np.isfinite(probe).all():
        msg = "The ViT readiness probe must return finite float32 features."
        raise ValueError(msg)
    return encoder, native, processor


def load_encoder(config: Config) -> LoadedEncoder:
    """Load one checkpoint and probe the configured CUDA, MPS or CPU device."""
    device = select_feature_device(config.feature_device)
    fallback = None
    try:
        encoder, native, processor = _load_backbone(config, device)
    except (RuntimeError, NotImplementedError) as error:
        if (
            config.feature_device != "auto"
            or device == "cpu"
            or not known_backend_failure(error, device)
        ):
            raise
        fallback = f"{device}: {type(error).__name__}: {error}"
    if fallback is not None:
        warnings.warn(
            f"ViT auto readiness failed, using CPU. {fallback}", RuntimeWarning, stacklevel=2
        )
        device = "cpu"
        encoder, native, processor = _load_backbone(config, device)
    runtime = RuntimeInfo(
        requested_device=config.feature_device,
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
    return LoadedEncoder(encoder, runtime, native, processor)


def _encoder_identity(config: Config, runtime: RuntimeInfo) -> dict[str, object]:
    return {
        "model_id": config.model_id,
        "revision": config.model_revision,
        "implementation": digest(
            Path(inspect.getfile(ViTRegionEncoder)).read_text(encoding="utf-8")
        ),
        "device": runtime.device,
        "batch_size": runtime.feature_batch_size,
        "threads": runtime.thread_count,
        "dtype": runtime.encoder_dtype,
        "versions": {
            name: version(name) for name in ("torch", "transformers", "numpy", "Pillow", "shapiq")
        },
    }


def _feature_tensor(payload: Mapping[str, object], count: int) -> torch.Tensor:
    features = payload["features"]
    if (
        not isinstance(features, torch.Tensor)
        or features.ndim != 2
        or features.shape[0] != count
        or features.dtype != torch.float32
        or not torch.isfinite(features).all()
    ):
        msg = "Expected one finite float32 feature vector per input."
        raise ValueError(msg)
    return features


def image_features(
    topic: Path,
    encoder: ViTRegionEncoder,
    runtime: RuntimeInfo,
    config: Config,
    *,
    image_ids: Sequence[str],
    image_at: Callable[[int], RGBImage],
    image_hashes: Sequence[str] | None = None,
) -> torch.Tensor:
    """Cache full-image features in the order of the supplied records."""
    ids = list(image_ids)
    if (
        not ids
        or len(ids) != len(set(ids))
        or (image_hashes is not None and len(image_hashes) != len(ids))
    ):
        msg = "Supply unique full-image IDs and an optional matching sequence of file hashes."
        raise ValueError(msg)
    manifest = {
        "schema": 1,
        "encoder": _encoder_identity(config, runtime),
        "image_ids": ids,
        "image_hashes": None if image_hashes is None else list(image_hashes),
    }

    def compute() -> Mapping[str, object]:
        started = time.perf_counter()
        size = runtime.feature_batch_size
        batches = []
        for start in range(0, len(ids), size):
            images = [image_at(index) for index in range(start, min(start + size, len(ids)))]
            batches.append(torch.from_numpy(encoder.encode_images(images)))
        print(f"Full-image ViT features: {len(ids)} rows in {time.perf_counter() - started:.1f} s")
        return {"features": torch.cat(batches)}

    path = topic / "outputs" / "features" / f"full_{digest(ids)[:20]}.pt"
    payload, loaded = load_or_compute(path, manifest, compute)
    features = _feature_tensor(payload, len(ids))
    print(f"Full-image feature shape {tuple(features.shape)}, cache={loaded}")
    return features


class _TwoOutcomeLogits(nn.Module):
    """Expose each binary label as its own categorical distribution with two outcomes."""

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        """Return zero absence logits and the raw presence logits."""
        return torch.stack((torch.zeros_like(logits), logits), dim=-1)


def masked_bce(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Mean binary cross entropy over confirmed target entries, with zero unknown gradients."""
    known = (targets == 0) | (targets == 1)
    return binary_cross_entropy_with_logits(
        logits[known], targets[known].to(dtype=logits.dtype), reduction="sum"
    ) / known.sum().clamp_min(1)


def _train_head(
    head: nn.Module,
    features: torch.Tensor,
    targets: torch.Tensor,
    train: torch.Tensor,
    validation: torch.Tensor,
    seed: int,
    config: Config,
) -> HeadCheckpoint:
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        loader = DataLoader(
            TensorDataset(features[train], targets[train]),
            batch_size=config.batch_size,
            shuffle=True,
            generator=torch.Generator().manual_seed(seed),
        )
        optimizer = torch.optim.AdamW(
            head.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
        )
        best_loss, best_state, best_epoch, stale = float("inf"), None, 0, 0
        history: list[float] = []
        for epoch in range(1, config.max_epochs + 1):
            head.train()
            for batch, target in loader:
                optimizer.zero_grad(set_to_none=True)
                masked_bce(head(batch)[..., 1], target).backward()
                optimizer.step()
            head.eval()
            with torch.no_grad():
                loss = float(masked_bce(head(features[validation])[..., 1], targets[validation]))
            if not np.isfinite(loss):
                msg = "Training produced a non-finite validation loss."
                raise ValueError(msg)
            history.append(loss)
            if loss < best_loss:
                best_loss, best_epoch, stale = loss, epoch, 0
                best_state = {
                    name: tensor.detach().clone() for name, tensor in head.state_dict().items()
                }
            else:
                stale += 1
            if stale >= config.patience:
                break
    if best_state is None:
        msg = "Training produced no valid checkpoint."
        raise RuntimeError(msg)
    return {"state": best_state, "best_epoch": best_epoch, "validation_loss": history}


def _fit_rows(indices: Sequence[int], targets: torch.Tensor, split: str) -> torch.Tensor:
    if (
        not indices
        or len(set(indices)) != len(indices)
        or min(indices) < 0
        or max(indices) >= len(targets)
    ):
        msg = f"Expected nonempty, unique, in-range {split} row indices."
        raise ValueError(msg)
    rows = torch.as_tensor(list(indices), dtype=torch.long)
    labels = targets[rows]
    if not (torch.isnan(labels) | (labels == -1) | (labels == 0) | (labels == 1)).all():
        msg = f"{split} labels must be 0, 1 or unknown (-1 or NaN)."
        raise ValueError(msg)
    if not ((labels == 0).any(dim=0) & (labels == 1).any(dim=0)).all():
        msg = f"Each label needs confirmed positive and negative examples in {split}."
        raise ValueError(msg)
    return rows[((labels == 0) | (labels == 1)).any(dim=1)]


def fit_heads(
    topic: Path,
    features: torch.Tensor,
    targets: ArrayLike,
    train_indices: Sequence[int],
    validation_indices: Sequence[int],
    config: Config,
    *,
    image_ids: Sequence[str] | None = None,
) -> FittedHeads:
    """Fit independent heads using only known train/validation entries."""
    labels = torch.from_numpy(np.asarray(targets, dtype=np.float32))
    if (
        features.ndim != 2
        or features.shape[1] == 0
        or labels.ndim != 2
        or features.shape[0] != labels.shape[0]
        or labels.shape[1] == 0
    ):
        msg = "Features and label matrices must have matching rows and nonempty final axes."
        raise ValueError(msg)
    ids = (
        tuple(str(index) for index in range(len(labels))) if image_ids is None else tuple(image_ids)
    )
    if len(ids) != len(labels) or len(set(ids)) != len(ids):
        msg = "Each training input row must have a unique image ID."
        raise ValueError(msg)
    train_list, validation_list = list(train_indices), list(validation_indices)
    if set(train_list).intersection(validation_list):
        msg = "Train and validation rows must be disjoint."
        raise ValueError(msg)
    train = _fit_rows(train_list, labels, "train")
    validation = _fit_rows(validation_list, labels, "validation")
    train_ids = tuple(ids[index] for index in train.tolist())
    validation_ids = tuple(ids[index] for index in validation.tolist())
    features = features.detach().float().cpu()
    checked_rows = torch.cat((train, validation))
    if not torch.isfinite(features[checked_rows]).all():
        msg = "Train and validation features must be finite."
        raise ValueError(msg)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(config.seed)
        head = nn.Sequential(
            nn.Linear(features.shape[1], config.hidden_size),
            nn.ReLU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.hidden_size, labels.shape[1]),
            _TwoOutcomeLogits(),
        )
        factory = cast("_EnsembleFactory", ensemble)
        model = factory(
            head,
            num_members=len(config.head_seeds),
            reset_params=True,
            predictor_type="logit_classifier",
        )

    manifest = {
        "schema": 1,
        "training_implementation": digest(
            inspect.getsource(masked_bce) + inspect.getsource(_train_head)
        ),
        "features": digest(features[checked_rows]),
        "targets": digest(labels[checked_rows]),
        "train_ids": list(train_ids),
        "validation_ids": list(validation_ids),
        "seed": config.seed,
        "head_seeds": list(config.head_seeds),
        "hidden_size": config.hidden_size,
        "dropout": config.dropout,
        "batch_size": config.batch_size,
        "epochs": config.max_epochs,
        "patience": config.patience,
        "learning_rate": config.learning_rate,
        "weight_decay": config.weight_decay,
        "threads": torch.get_num_threads(),
        "versions": {
            name: value
            for name, value in package_versions().items()
            if name in {"torch", "probly", "probly_source"}
        },
    }

    def compute() -> Mapping[str, object]:
        return {
            "checkpoints": [
                _train_head(member, features, labels, train, validation, seed, config)
                for member, seed in zip(model, config.head_seeds, strict=True)
            ]
        }

    payload, loaded = load_or_compute(topic / "models" / "heads.pt", manifest, compute)
    checkpoints = tuple(cast("list[HeadCheckpoint]", payload["checkpoints"]))
    for head, checkpoint in zip(model, checkpoints, strict=True):
        head.load_state_dict(checkpoint["state"])
    fingerprint = digest({name: digest(value) for name, value in model.state_dict().items()})
    model.double().eval()
    result = FittedHeads(
        model,
        cast("_TensorRepresenter", representer(model, sample_axis=0)),
        checkpoints,
        fingerprint,
        loaded,
        labels.shape[1],
        train_ids,
        validation_ids,
    )
    print(f"Selected epochs {[item['best_epoch'] for item in checkpoints]}, cache={loaded}")
    return result


def _probability_sample(probabilities: NDArray[np.float64]) -> CategoricalDistributionSample:
    if (
        probabilities.ndim != 3
        or probabilities.shape[0] == 0
        or probabilities.shape[2] == 0
        or not np.isfinite(probabilities).all()
        or np.any((probabilities < 0) | (probabilities > 1))
    ):
        msg = "Expected valid probabilities with sample, row, and binary-label axes."
        raise ValueError(msg)
    result = create_sample(
        [
            create_categorical_distribution(np.stack((1 - member, member), axis=-1))
            for member in probabilities
        ],
        sample_axis=0,
    )
    if not isinstance(result, CategoricalDistributionSample):
        msg = "Expected a probly categorical distribution sample."
        raise TypeError(msg)
    return result


def member_probabilities(
    heads: FittedHeads,
    features: torch.Tensor,
    config: Config,
    *,
    method: Method,
    mc_samples: int | None = None,
) -> NDArray[np.float64]:
    """Record probabilities in sample, input row, label axis order, with stable MC identities."""
    samples = config.mc_samples if mc_samples is None else mc_samples
    if samples < 1:
        msg = "The MC sample count must be positive."
        raise ValueError(msg)
    if method == "ensemble":
        model, produce, n_samples = heads.model, heads.representer, len(heads.model)
    elif method == "mc_dropout":
        model = heads.model[0]
        produce = cast("_TensorRepresenter", Sampler(model, num_samples=samples, sample_axis=0))
        n_samples = samples
    else:
        msg = f"Unknown uncertainty method {method!r}."
        raise ValueError(msg)
    if features.ndim != 2:
        msg = "Head features must be a matrix with one row per input."
        raise ValueError(msg)
    result = np.empty((n_samples, len(features), heads.n_labels), dtype=np.float64)
    if not len(features):
        return result
    context = torch_cpu_context(model)
    for index, row in enumerate(features.detach().double().cpu().split(1)):
        with context(config.mc_seed):
            sample = produce(row)
            if not isinstance(sample, CategoricalDistributionSample) or sample.is_weighted:
                msg = "Expected an unweighted categorical sample of per-label distributions."
                raise TypeError(msg)
            distributions = cast("CategoricalDistribution", sample.samples)
            probabilities = cast("torch.Tensor", distributions.probabilities)
            expected = (n_samples, 1, heads.n_labels, 2)
            if probabilities.shape != expected:
                msg = (
                    f"Expected member probabilities of shape {expected}, got {probabilities.shape}."
                )
                raise ValueError(msg)
            result[:, index, :] = probabilities[:, 0, :, 1].detach().cpu().numpy()
    if not np.isfinite(result).all() or np.any((result < 0) | (result > 1)):
        msg = "Expected finite member probabilities in [0, 1]."
        raise ValueError(msg)
    return result


def predict_probabilities(
    heads: FittedHeads,
    features: torch.Tensor,
    config: Config,
    *,
    method: Method = "ensemble",
    mc_samples: int | None = None,
) -> NDArray[np.float64]:
    """Return one mean marginal probability per row and label."""
    members = member_probabilities(heads, features, config, method=method, mc_samples=mc_samples)
    return np.asarray(categorical_from_mean(_probability_sample(members)).probabilities)[..., 1]


def _quantification_arrays(
    representation: CategoricalDistributionSample,
) -> dict[str, NDArray[np.float64]]:
    result = decompose(representation)
    return {
        "probability": np.asarray(categorical_from_mean(representation).probabilities)[..., 1],
        "total": np.asarray(result["total"]),
        "aleatoric": np.asarray(result["aleatoric"]),
        "epistemic": np.asarray(result["epistemic"]),
    }


def quantify_members(members: NDArray[np.float64]) -> dict[str, NDArray[np.float64]]:
    """Quantify member probabilities into row-by-label P, TU, AU, and EU matrices."""
    return _quantification_arrays(_probability_sample(members))
