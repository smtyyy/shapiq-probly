"""Frozen ViT features, fitted probly heads, and Oxford masking comparisons.

The notebook keeps the scientific choices visible. These helpers reuse the existing Oxford split,
training loop, Torch cache, scalar games, exact computers, and benchmark runner.
"""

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
import pandas as pd
import torch
from experiments._shared.oxford import OxfordTraining, prepare_data, train_head
from experiments._shared.regions import all_coalitions, coalition_rows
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
from probly.metrics import brier_loss_per_instance, log_loss_per_instance
from probly.representer import representer
from probly.transformation import ensemble
from torch import nn

from shapiq import KernelSHAP, KernelSHAPIQ
from shapiq_benchmark import Benchmark, run
from shapiq_games.probly import ProblyGame, ProblyPredictor, torch_cpu_context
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

    from shapiq import InteractionValues
    from shapiq.typing import CoalitionMatrix, FloatVector
    from shapiq_games.vision import ViTRegionFeatures

Mode = Literal["blur", "mask", "remove"]
MODES: tuple[Mode, ...] = ("blur", "mask", "remove")
OUTPUTS = {"P": "probability", "TU": "total", "AU": "aleatoric", "EU": "epistemic"}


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
    benchmark_seeds: tuple[int, ...] = (0, 1, 2)

    def __post_init__(self) -> None:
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


@dataclass(frozen=True)
class FeatureTable:
    """A measured feature computation; cache lookup time is separate from original inference."""

    features: torch.Tensor
    coalitions: CoalitionMatrix
    encoder_s: float
    lookup_s: float
    loaded_from_cache: bool

    def inputs(self, query: CoalitionMatrix) -> torch.Tensor:
        """Return coalition features in the caller's order, with row zero's player as high bit."""
        return self.features[coalition_rows(query)].double()


@dataclass(frozen=True)
class Explanation:
    """Four scalar views, exact explanations, and common regions for one image and intervention."""

    image_id: str
    mode: Mode
    target: int
    true_class: int
    bound: ViTRegionFeatures
    table: FeatureTable
    games: dict[str, ProblyGame]
    scores: dict[str, FloatVector]
    exact: dict[str, dict[str, InteractionValues]]
    head_quantification_s: float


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


def fit_heads(
    topic: Path, data: PreparedData, features: torch.Tensor, config: Config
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
    train_ids = [data["identities"]["trainval"][i] for i in data["train"].tolist()]
    validation_ids = [data["identities"]["trainval"][i] for i in data["validation"].tolist()]
    manifest = {
        "schema": 1,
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
        "feature_digest": digest(features),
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
                    data["train"],
                    data["validation"],
                    seed,
                    config,
                )
            )
        return {"checkpoints": checkpoints}

    payload, loaded = load_or_compute(topic / "models" / "vit_heads.pt", manifest, compute)
    checkpoints = cast("list[HeadCheckpoint]", payload["checkpoints"])
    fingerprint = hashlib.sha256()
    for member, checkpoint in zip(model, checkpoints, strict=True):
        member.load_state_dict(checkpoint["state"])
        for name, tensor in sorted(checkpoint["state"].items()):
            fingerprint.update(name.encode())
            fingerprint.update(digest(tensor).encode())
    model.cpu().double().eval()
    rep = cast("TensorRepresenter", representer(model))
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


def bind_mode(
    encoder: ViTRegionEncoder, image: NDArray[np.uint8], mode: Mode, grid: tuple[int, int]
) -> ViTRegionFeatures:
    """Select public image-space blur or the two public token-space interventions."""
    if mode == "blur":
        return encoder.bind(image, grid=grid, fill="blur")
    return encoder.bind(image, grid=grid, mask_strategy=mode)


def coalition_table(
    topic: Path,
    bound: ViTRegionFeatures,
    image_id: str,
    mode: Mode,
    config: Config,
    runtime: RuntimeInfo,
) -> FeatureTable:
    """Store real encoder time separately from subsequent local table lookup time."""
    coalitions = all_coalitions(bound.n_players)
    manifest = {
        "schema": 1,
        "encoder": encoder_identity(config, runtime),
        "image_id": image_id,
        "image_digest": digest(torch.from_numpy(bound.image.copy())),
        "regions_digest": digest(torch.from_numpy(bound.regions.copy())),
        "mode": mode,
        "coalitions_digest": digest(torch.from_numpy(coalitions)),
    }

    def compute() -> Mapping[str, object]:
        started = time.perf_counter()
        values = bound(coalitions)
        return {"features": torch.from_numpy(values), "encoder_s": time.perf_counter() - started}

    started = time.perf_counter()
    payload, loaded = load_or_compute(
        topic / "outputs" / f"{image_id}_{mode}_features.pt", manifest, compute
    )
    elapsed = time.perf_counter() - started
    features = payload["features"]
    if (
        not isinstance(features, torch.Tensor)
        or features.ndim != 2
        or features.dtype != torch.float32
        or features.shape[0] != len(coalitions)
        or not torch.isfinite(features).all()
    ):
        msg = "Expected one finite ViT feature vector per coalition."
        raise ValueError(msg)
    return FeatureTable(
        features,
        coalitions,
        float(cast("float", payload["encoder_s"])),
        elapsed if loaded else 0.0,
        loaded,
    )


def explain_table(
    image_id: str,
    mode: Mode,
    target: int,
    true_class: int,
    bound: ViTRegionFeatures,
    table: FeatureTable,
    heads: FittedHeads,
    seed: int,
) -> Explanation:
    """Compose public scalar game views and exact benchmark references from one feature table."""
    predictor = ProblyPredictor(
        heads.representer,
        preprocess=table.inputs,
        class_index=target,
        evaluation_context=torch_cpu_context(heads.model),
        random_state=seed,
    )
    game = ProblyGame(bound.n_players, predictor, normalize=False)
    games = {short: game.for_output(output) for short, output in OUTPUTS.items()}
    started = time.perf_counter()
    values = {short: scalar_game(table.coalitions) for short, scalar_game in games.items()}
    head_s = time.perf_counter() - started
    np.testing.assert_allclose(values["TU"], values["AU"] + values["EU"], atol=1e-10)
    exact: dict[str, dict[str, InteractionValues]] = {}
    for short, scalar_game in games.items():
        benchmark = Benchmark(scalar_game)
        sv = benchmark.exact_values("SV", 1)
        ksii = benchmark.exact_values("k-SII", 2)
        for explanation in (sv, ksii):
            np.testing.assert_allclose(explanation.baseline_value, values[short][0], atol=1e-9)
            np.testing.assert_allclose(
                sum(value for key, value in explanation.dict_values.items() if key)
                + explanation.baseline_value,
                values[short][-1],
                atol=1e-9,
            )
        exact[short] = {"SV": sv, "k-SII": ksii}
    for index in ("SV", "k-SII"):
        total, aleatoric, epistemic = (exact[short][index] for short in ("TU", "AU", "EU"))
        keys = sorted(
            total.dict_values.keys() | aleatoric.dict_values.keys() | epistemic.dict_values.keys()
        )
        np.testing.assert_allclose(
            [total[key] for key in keys],
            [aleatoric[key] + epistemic[key] for key in keys],
            atol=1e-9,
        )
    return Explanation(
        image_id, mode, target, true_class, bound, table, games, values, exact, head_s
    )


def approximation_benchmarks(explanations: Sequence[Explanation], config: Config) -> pd.DataFrame:
    """Measure approximation error against each strategy's own exact reference, without ViT calls."""
    frames = []
    for explanation in explanations:
        for short, game in explanation.games.items():
            benchmark = Benchmark(game)
            for index, order, approximator in (("SV", 1, KernelSHAP), ("k-SII", 2, KernelSHAPIQ)):
                frame = run(
                    benchmark,
                    [approximator],
                    config.budgets,
                    index=index,
                    order=order,
                    seeds=config.benchmark_seeds,
                )
                frames.append(
                    frame.assign(image_id=explanation.image_id, mode=explanation.mode, output=short)
                )
    result = pd.concat(frames, ignore_index=True)
    if not (result["status"] == "ok").all():
        msg = "At least one requested approximation benchmark failed or is unsupported."
        raise RuntimeError(msg)
    return result


def quality_coalitions(config: Config) -> CoalitionMatrix:
    """Sample the same unique subsets at each visible count for all images and strategies."""
    n = config.grid[0] * config.grid[1]
    rng = np.random.default_rng(config.coalition_seed)
    exhaustive = all_coalitions(n)
    rows = []
    for count in range(n + 1):
        candidates = exhaustive[exhaustive.sum(axis=1) == count]
        rows.extend(
            candidates[
                rng.choice(
                    len(candidates), size=min(config.quality_draws, len(candidates)), replace=False
                )
            ]
        )
    return np.asarray(rows, dtype=bool)


def quality_metrics(
    topic: Path,
    data: PreparedData,
    indices: Sequence[int],
    encoder: ViTRegionEncoder,
    heads: FittedHeads,
    config: Config,
    runtime: RuntimeInfo,
) -> pd.DataFrame:
    """Evaluate partial-input losses, full-image-teacher shift, and real model time separately."""
    coalitions = quality_coalitions(config)
    manifest = {
        "schema": 1,
        "encoder": encoder_identity(config, runtime),
        "heads": heads.fingerprint,
        "image_ids": [data["identities"]["test"][index] for index in indices],
        "coalitions": coalitions.astype(int).tolist(),
        "labels": data["labels"]["test"][list(indices)].tolist(),
    }

    def compute() -> Mapping[str, object]:
        rows = []
        for index in indices:
            image = source_image(data, "test", index)
            teacher = mean_probabilities(heads, torch.from_numpy(encoder.encode_images([image])))[0]
            for mode in MODES:
                bound = bind_mode(encoder, image, mode, config.grid)
                for count in range(bound.n_players + 1):
                    query = coalitions[coalitions.sum(axis=1) == count]
                    started = time.perf_counter()
                    features = torch.from_numpy(bound(query))
                    encoder_s = time.perf_counter() - started
                    probabilities = mean_probabilities(heads, features)
                    labels = np.full(len(query), int(data["labels"]["test"][index]), dtype=np.int64)
                    nll = np.asarray(log_loss_per_instance(probabilities, labels), dtype=float)
                    brier = np.asarray(brier_loss_per_instance(probabilities, labels), dtype=float)
                    shift = np.abs(probabilities - teacher).sum(axis=1)
                    rows.extend(
                        {
                            "image_id": data["identities"]["test"][index],
                            "mode": mode,
                            "visible_count": count,
                            "visible_fraction": count / bound.n_players,
                            "nll": float(nll[row]),
                            "brier": float(brier[row]),
                            "teacher_l1": float(shift[row]),
                            "encoder_s_per_coalition": encoder_s / len(query),
                        }
                        for row in range(len(query))
                    )
        return {"rows": rows}

    payload, loaded = load_or_compute(topic / "outputs" / "quality_metrics.pt", manifest, compute)
    print("Quality metrics cache:", loaded)
    result = pd.DataFrame(cast("list[dict[str, object]]", payload["rows"]))
    result["timing_source"] = "cached previous measurement" if loaded else "measured this run"
    return result
