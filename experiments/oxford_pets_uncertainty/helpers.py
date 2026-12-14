"""Typed data, hardware preparation, frozen features, and head training for Oxford Pets.

Uncertainty quantification and cooperative games belong to probly and shapiq. This module only
prepares the experiment's data and fitted models; it does not run an experiment on import.
"""

from __future__ import annotations

import platform
import warnings
from dataclasses import dataclass
from importlib.metadata import version
from typing import (
    TYPE_CHECKING,
    Literal,
    Protocol,
    TypedDict,
    cast as type_cast,
)

import numpy as np
import torch
from experiments._shared.oxford import OxfordTraining, train_head
from experiments._shared.regions import all_coalitions, coalition_rows
from experiments._shared.runtime import (
    HeadCheckpoint,
    RuntimeInfo,
    available_feature_backends,
    digest,
    known_backend_failure,
    package_versions,
    select_feature_device,
)
from experiments._shared.torch_cache import load_or_compute
from numpy.typing import NDArray
from PIL import Image
from probly.decider import categorical_from_mean
from probly.metrics import (
    brier_loss_per_instance,
    log_loss_per_instance,
    zero_one_loss_per_instance,
)
from probly.representer import Sampler, representer
from probly.transformation import cast, ensemble, subensemble
from torch import nn
from torchvision.models import VGG16_Weights, vgg16
from torchvision.transforms import (
    InterpolationMode,
    functional as vision_functions,
)

from shapiq_games.vision import get_superpixels, grid_regions

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping
    from pathlib import Path

    from experiments._shared.oxford import PreparedData, Split, TensorRepresenter

    from shapiq.typing import CoalitionMatrix
    from shapiq_games.probly import ImageProblyGame

Condition = Literal["full", "scarce"]
Method = Literal["ensemble", "mc_dropout"]
RegionMode = Literal["grid", "trimap", "superpixels"]
RGBImage = NDArray[np.uint8]
SUPERPIXEL_TARGET = 9
_TRIMAP_NAMES = {1: "Pet", 2: "Background", 3: "Unclassified"}


@dataclass(frozen=True)
class Config(OxfordTraining):
    """Research settings; scientific and runtime cache identities are kept separate."""

    n_images: int = 3
    scarce_per_class: int = 20
    subset_seed: int = 10
    mc_samples: int = 64
    feature_batch_size: int = 4
    feature_device: str = "auto"


class FrozenFeatures(TypedDict):
    """One shared frozen feature tensor per split and its input provenance."""

    trainval: torch.Tensor
    test: torch.Tensor
    provenance: dict[Split, dict[str, object]]


class TrainingSettings(TypedDict):
    """Settings that change initialization, optimization, or checkpoint selection."""

    architecture: str
    initialization_seed: int
    head_seeds: list[int]
    dropout: float
    batch_size: int
    max_epochs: int
    patience: int
    learning_rate: float
    weight_decay: float
    dtype: Literal["float32"]


class TrainingIdentity(TypedDict):
    """Scientific identity independent of plotting, MC sampling, and encoder placement."""

    schema: int
    config: TrainingSettings
    train_ids: list[str]
    validation_ids: list[str]
    features: str
    versions: dict[str, str]


class ConditionRecord(TypedDict):
    """The selected heads together with their scientific cache identity."""

    manifest: TrainingIdentity
    heads: list[HeadCheckpoint]


class FittedCondition(TypedDict):
    """A composed model and equivalent lightweight predictors for cached features."""

    subensemble: nn.ModuleList
    heads: nn.ModuleList
    mc_head: nn.Sequential
    record: ConditionRecord
    representers: dict[Method, TensorRepresenter]


class CacheContents(TypedDict, total=False):
    """Tensor and checkpoint fields allowed in the experiment's weights-only caches."""

    features: torch.Tensor
    coalitions: torch.Tensor
    heads: list[HeadCheckpoint]


class CachePayload(CacheContents):
    """A cache payload with required identity metadata."""

    manifest: Mapping[str, object]


class ExternalFeatures(TypedDict):
    """The original Oxford feature format, accepted only after explicit validation."""

    manifest: dict[str, object]
    labels: torch.Tensor
    features: torch.Tensor


class _ResizePIL(Protocol):
    def __call__(
        self,
        image: Image.Image,
        size: list[int],
        *,
        interpolation: InterpolationMode,
        antialias: bool,
    ) -> Image.Image: ...


class _CenterCropPIL(Protocol):
    def __call__(self, image: Image.Image, output_size: list[int]) -> Image.Image: ...


class _TorchSubensembleFactory(Protocol):
    def __call__(
        self,
        base: nn.Module,
        *,
        num_heads: int,
        head: nn.Sequential,
        reset_params: bool,
        predictor_type: Literal["logit_classifier"],
    ) -> nn.ModuleList: ...


class _TorchEnsembleFactory(Protocol):
    def __call__(
        self,
        base: nn.Sequential,
        *,
        num_members: int,
        reset_params: bool,
        predictor_type: Literal["logit_classifier"],
    ) -> nn.ModuleList: ...


class _TorchCastFactory(Protocol):
    def __call__(
        self, base: nn.Sequential, *, predictor_type: Literal["logit_classifier"]
    ) -> nn.Sequential: ...


# These documented runtime signatures are narrower than third-party annotations: torchvision's
# functional transforms accept PIL images, and probly's decorator adds predictor_type while its
# Torch dispatch returns real ModuleLists. Keep those bridges at the external API boundary.
_resize_pil = type_cast("_ResizePIL", vision_functions.resize)
_center_crop_pil = type_cast("_CenterCropPIL", vision_functions.center_crop)
_torch_subensemble = type_cast("_TorchSubensembleFactory", subensemble)
_torch_ensemble = type_cast("_TorchEnsembleFactory", ensemble)
_torch_cast = type_cast("_TorchCastFactory", cast)


def _check_encoder_ready(encoder: nn.Module, device: str, batch_size: int) -> None:
    """Run the configured float32 VGG batch once, checking backend readiness and capacity."""
    encoder.to(device)
    batch = torch.zeros((batch_size, 3, 224, 224), dtype=torch.float32, device=device)
    with torch.no_grad(), torch.backends.cudnn.flags(benchmark=False, deterministic=True):
        output = encoder(batch)
    if (
        not isinstance(output, torch.Tensor)
        or output.shape != (batch_size, 4096)
        or not torch.isfinite(output).all()
    ):
        msg = "VGG readiness must produce finite float32 features with shape (batch_size, 4096)."
        raise ValueError(msg)
    if output.dtype != torch.float32:
        msg = "The feature encoder must produce float32 output."
        raise ValueError(msg)


def prepare_encoder(
    encoder: nn.Module, config: Config, *, selected_device: str | None = None
) -> tuple[nn.Module, RuntimeInfo]:
    """Verify a backend once; auto mode may fall back to CPU on known readiness failures."""
    if config.feature_batch_size <= 0:
        msg = "feature_batch_size must be positive."
        raise ValueError(msg)
    device = (
        select_feature_device(config.feature_device) if selected_device is None else selected_device
    )
    encoder.requires_grad_(requires_grad=False).float().eval()
    fallback_reason = None
    try:
        _check_encoder_ready(encoder, device, config.feature_batch_size)
    except (RuntimeError, NotImplementedError) as error:
        if device == "cpu" or not known_backend_failure(error, device):
            raise
        if config.feature_device != "auto":
            msg = f"Requested feature device {device!r} failed VGG readiness: {error}"
            raise RuntimeError(msg) from error
        fallback_reason = f"{device}: {type(error).__name__}: {error}"
        warnings.warn(
            f"Automatic feature device failed readiness; using CPU. {fallback_reason}",
            RuntimeWarning,
            stacklevel=2,
        )
        device = "cpu"
        _check_encoder_ready(encoder, device, config.feature_batch_size)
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
        fallback_reason=fallback_reason,
    )
    return encoder, runtime


def cached(
    path: Path, manifest: Mapping[str, object], compute: Callable[[], CacheContents]
) -> CachePayload:
    """Reuse a matching weights-only-readable payload; consumers validate its tensor fields."""
    payload, hit = load_or_compute(path, manifest, compute)
    if hit:
        print(f"Cache: {path.name}")
    return type_cast("CachePayload", payload)


def load_encoder(
    topic: Path, config: Config, *, weights_root: Path | None = None
) -> tuple[nn.Module, RuntimeInfo]:
    """Load fixed VGG weights and verify the selected feature-extraction backend."""
    selected_device = select_feature_device(config.feature_device)
    weights_root = topic / "models" / "torch_hub" if weights_root is None else weights_root
    original_hub_dir = torch.hub.get_dir()
    torch.hub.set_dir(str(weights_root))
    try:
        model = vgg16(weights=VGG16_Weights.IMAGENET1K_V1)
    finally:
        torch.hub.set_dir(original_hub_dir)
    model.classifier[-1] = nn.Identity()
    return prepare_encoder(model, config, selected_device=selected_device)


def _crop_pil(image: Image.Image, *, labels: bool = False) -> Image.Image:
    """Apply the VGG spatial geometry, preserving discrete annotation labels."""
    transform = VGG16_Weights.IMAGENET1K_V1.transforms()
    resized = _resize_pil(
        image,
        transform.resize_size,
        interpolation=InterpolationMode.NEAREST if labels else transform.interpolation,
        antialias=True if labels else transform.antialias,
    )
    return _center_crop_pil(resized, transform.crop_size)


def crop_image(image: Image.Image) -> RGBImage:
    """Apply the VGG weights' PIL spatial transform once, before coalition masking."""
    return np.asarray(_crop_pil(image.convert("RGB")), dtype=np.uint8).copy()


def image_regions(
    image: Image.Image,
    crop: RGBImage,
    *,
    mode: RegionMode,
    data_root: Path,
    image_id: str,
) -> tuple[NDArray[np.intp], tuple[str, ...]]:
    """Return a player ID per pixel and the names in player order."""
    if mode == "grid":
        labels = grid_regions(*crop.shape[:2], rows=3, cols=3)
    elif mode == "superpixels":
        labels = get_superpixels(crop, n_segments=SUPERPIXEL_TARGET)
    elif mode == "trimap":
        path = data_root / "oxford-iiit-pet" / "annotations" / "trimaps" / f"{image_id}.png"
        if not path.is_file():
            msg = f"Oxford trimap for {image_id} is missing at {path}. Check DATA_ROOT."
            raise FileNotFoundError(msg)
        with Image.open(path) as mask:
            if mask.size != image.size or mask.mode not in {"L", "P"}:
                msg = f"Oxford trimap for {image_id} must be a label image matching {image.size}."
                raise ValueError(msg)
            labels = np.asarray(_crop_pil(mask, labels=True))
        if labels.shape != crop.shape[:2] or not np.isin(labels, tuple(_TRIMAP_NAMES)).all():
            msg = f"Oxford trimap for {image_id} must match the crop and use labels 1, 2, and 3."
            raise ValueError(msg)
    else:
        msg = f"Unknown region mode {mode!r}. Use 'grid', 'trimap', or 'superpixels'."
        raise ValueError(msg)

    present, player_ids = np.unique(labels.ravel(), return_inverse=True)
    names = (
        tuple(_TRIMAP_NAMES[int(label)] for label in present)
        if mode == "trimap"
        else tuple(f"Region {player}" for player in range(len(present)))
    )
    return player_ids.reshape(labels.shape), names


def encode_crops(
    encoder: nn.Module, crops: Iterable[RGBImage], batch_size: int = 4
) -> torch.Tensor:
    """Encode cropped RGB images once, using scoped deterministic cuDNN convolution settings."""
    transform = VGG16_Weights.IMAGENET1K_V1.transforms()
    parameter = next(encoder.parameters())
    outputs: list[torch.Tensor] = []
    pending: list[RGBImage] = []

    def encode_batch(images: list[RGBImage]) -> torch.Tensor:
        tensor = torch.stack(
            [vision_functions.to_tensor(Image.fromarray(image)) for image in images]
        )
        tensor = vision_functions.normalize(tensor, transform.mean, transform.std)
        with torch.no_grad(), torch.backends.cudnn.flags(benchmark=False, deterministic=True):
            features = encoder(tensor.to(device=parameter.device, dtype=parameter.dtype))
        if not isinstance(features, torch.Tensor):
            msg = "The VGG encoder must return a tensor."
            raise TypeError(msg)
        return features.detach().cpu().float()

    for crop in crops:
        pending.append(crop)
        if len(pending) == batch_size:
            outputs.append(encode_batch(pending))
            pending = []
    if pending:
        outputs.append(encode_batch(pending))
    features = torch.cat(outputs)
    if features.ndim != 2 or features.shape[1] != 4096 or not torch.isfinite(features).all():
        msg = "Expected finite VGG features with shape (n, 4096)."
        raise ValueError(msg)
    return features


def _feature_runtime(encoder: nn.Module, config: Config) -> dict[str, object]:
    """Record actual encoder placement and evaluation settings in feature cache identities."""
    parameter = next(encoder.parameters())
    return {
        "device": str(parameter.device),
        "dtype": str(parameter.dtype),
        "batch_size": config.feature_batch_size,
        "threads": torch.get_num_threads(),
        "cudnn_benchmark": False,
        "cudnn_deterministic": True,
    }


def split_features(
    topic: Path,
    data: PreparedData,
    encoder: nn.Module,
    config: Config,
    *,
    external_features: Mapping[Split, Path] | None = None,
) -> FrozenFeatures:
    """Cache shared frozen features, or validate explicitly supplied original feature files."""
    transform = VGG16_Weights.IMAGENET1K_V1.transforms()
    outputs: dict[Split, torch.Tensor] = {}
    provenance: dict[Split, dict[str, object]] = {}
    for split, dataset in data["datasets"].items():
        manifest: dict[str, object] = {
            "schema": 2,
            "split": split,
            "ids": data["identities"][split],
            "weights": str(VGG16_Weights.IMAGENET1K_V1),
            "preprocessing": repr(transform),
            "runtime": _feature_runtime(encoder, config),
            "versions": {name: version(name) for name in ("torch", "torchvision", "Pillow")},
        }
        if external_features and split in external_features:
            payload = type_cast(
                "ExternalFeatures",
                torch.load(external_features[split], map_location="cpu", weights_only=True),
            )
            source = payload["manifest"]
            preprocessing = source.get("preprocessing")
            if (
                source.get("image_ids") != manifest["ids"]
                or source.get("classes") != data["classes"]
                or source.get("weights") != manifest["weights"]
                or not isinstance(preprocessing, dict)
                or type_cast("Mapping[str, object]", preprocessing).get("description")
                != manifest["preprocessing"]
            ):
                msg = f"Explicit external {split} features describe another experiment."
                raise ValueError(msg)
            if not torch.equal(payload["labels"], data["labels"][split]):
                msg = "External feature labels differ from the official split."
                raise ValueError(msg)
            features = payload["features"]
            provenance[split] = {"origin": "explicit external features", **source}
            print(f"Explicit read-only features: {split}")
        else:
            cached_payload = cached(
                topic / "outputs" / f"{split}_features.pt",
                manifest,
                lambda dataset=dataset: {
                    "features": encode_crops(
                        encoder,
                        (crop_image(dataset[i][0]) for i in range(len(dataset))),
                        config.feature_batch_size,
                    )
                },
            )
            features = cached_payload["features"]
            provenance[split] = {"origin": "notebook extraction", **manifest}
        if (
            features.shape != (len(dataset), 4096)
            or features.dtype != torch.float32
            or not torch.isfinite(features).all()
        ):
            msg = f"Expected finite float32 {split} features with shape ({len(dataset)}, 4096)."
            raise ValueError(msg)
        outputs[split] = features
        provenance[split]["feature_digest"] = digest(features)
    return {"trainval": outputs["trainval"], "test": outputs["test"], "provenance": provenance}


def new_head(seed: int, config: Config) -> nn.Sequential:
    """Initialize a small head without disturbing the caller's CPU random stream."""
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        return nn.Sequential(nn.Dropout(config.dropout), nn.Linear(4096, 37))


def training_identity(
    config: Config, train_ids: list[str], validation_ids: list[str], feature_digest: str
) -> TrainingIdentity:
    """Separate head training from feature placement, display choices, and MC sample count."""
    versions = package_versions()
    return {
        "schema": 2,
        "config": {
            "architecture": "dropout-linear-4096x37-v1",
            "initialization_seed": config.seed,
            "head_seeds": list(config.head_seeds),
            "dropout": config.dropout,
            "batch_size": config.batch_size,
            "max_epochs": config.max_epochs,
            "patience": config.patience,
            "learning_rate": config.learning_rate,
            "weight_decay": config.weight_decay,
            "dtype": "float32",
        },
        "train_ids": train_ids,
        "validation_ids": validation_ids,
        "features": feature_digest,
        "versions": {
            name: versions[name]
            for name in ("torch", "probly", "probly_source")
            if name in versions
        },
    }


def _member_head(member: nn.Module) -> nn.Sequential:
    """Check the Torch subensemble dispatch's documented backbone/head composition."""
    if not isinstance(member, nn.Sequential) or not isinstance(member[1], nn.Sequential):
        msg = "The probly Torch subensemble must contain Sequential(backbone, head) members."
        raise TypeError(msg)
    return member[1]


def fitted_conditions(
    topic: Path,
    data: PreparedData,
    features: FrozenFeatures,
    encoder: nn.Module,
    config: Config,
) -> dict[Condition, FittedCondition]:
    """Train genuine subensemble heads and reuse equivalent predictors for cached features."""
    if config.scarce_per_class < 1:
        msg = "scarce_per_class must be positive."
        raise ValueError(msg)
    if not config.head_seeds or len(set(config.head_seeds)) != len(config.head_seeds):
        msg = "Provide at least one head seed and use each seed only once."
        raise ValueError(msg)
    rng = np.random.default_rng(config.subset_seed)
    labels = data["labels"]["trainval"]
    scarce: list[int] = []
    for breed in range(37):
        candidates = data["train"][labels[data["train"]] == breed].numpy()
        if config.scarce_per_class > len(candidates):
            msg = "scarce_per_class exceeds the training examples of one breed."
            raise ValueError(msg)
        scarce.extend(rng.choice(candidates, size=config.scarce_per_class, replace=False).tolist())
    results: dict[Condition, FittedCondition] = {}
    selections: tuple[tuple[Condition, torch.Tensor], ...] = (
        ("full", data["train"]),
        ("scarce", torch.tensor(sorted(scarce))),
    )
    feature_digest = digest(features["trainval"])
    for name, indices in selections:
        encoder_device = next(encoder.parameters()).device
        encoder.cpu()
        try:
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(config.seed)
                model = _torch_subensemble(
                    encoder,
                    num_heads=len(config.head_seeds),
                    head=new_head(config.seed, config),
                    reset_params=True,
                    predictor_type="logit_classifier",
                )
        finally:
            encoder.to(encoder_device)
        manifest = training_identity(
            config,
            [data["identities"]["trainval"][i] for i in indices.tolist()],
            [data["identities"]["trainval"][i] for i in data["validation"].tolist()],
            feature_digest,
        )
        cached_record = cached(
            topic / "models" / f"{name}_heads.pt",
            manifest,
            lambda indices=indices, model=model: {
                "heads": [
                    train_head(
                        _member_head(member),
                        features["trainval"],
                        labels,
                        indices,
                        data["validation"],
                        seed,
                        config,
                    )
                    for member, seed in zip(model, config.head_seeds, strict=True)
                ]
            },
        )
        record: ConditionRecord = {"manifest": manifest, "heads": cached_record["heads"]}
        heads = _torch_ensemble(
            new_head(config.head_seeds[0], config),
            num_members=len(config.head_seeds),
            reset_params=False,
            predictor_type="logit_classifier",
        )
        for member, head, fitted in zip(model, heads, record["heads"], strict=True):
            _member_head(member).load_state_dict(fitted["state"])
            _member_head(member).to(encoder_device)
            head.load_state_dict(fitted["state"])
        model.eval()
        heads.double().cpu().eval()
        mc_head = _torch_cast(
            new_head(config.head_seeds[0], config), predictor_type="logit_classifier"
        )
        mc_head.load_state_dict(record["heads"][0]["state"])
        mc_head.double().cpu().eval()
        results[name] = {
            "subensemble": model,
            "heads": heads,
            "mc_head": mc_head,
            "record": record,
            "representers": {
                "ensemble": type_cast("TensorRepresenter", representer(heads)),
                "mc_dropout": type_cast(
                    "TensorRepresenter", Sampler(mc_head, num_samples=config.mc_samples)
                ),
            },
        }
    return results


def validation_scores(
    reference: TensorRepresenter, features: torch.Tensor, labels: torch.Tensor
) -> dict[str, float]:
    """Evaluate the ensemble mean on the same validation rows used for early stopping."""
    if len(features) == 0 or labels.shape != (len(features),):
        msg = "Provide one validation label per feature row and at least one row."
        raise ValueError(msg)
    with torch.no_grad():
        distribution = categorical_from_mean(reference.represent(features.double()))
        probabilities = np.asarray(distribution.probabilities, dtype=np.float64)
    if probabilities.ndim != 2 or len(probabilities) != len(labels):
        msg = "Expected one categorical distribution per validation example."
        raise ValueError(msg)
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0, atol=1e-10)
    targets = labels.numpy()
    scores = {
        "accuracy": 1.0
        - float(
            np.asarray(zero_one_loss_per_instance(probabilities, targets), dtype=np.float64).mean()
        ),
        "log_loss_nats": float(
            np.asarray(log_loss_per_instance(probabilities, targets), dtype=np.float64).mean()
        ),
        "brier": float(
            np.asarray(brier_loss_per_instance(probabilities, targets), dtype=np.float64).mean()
        ),
    }
    if not all(np.isfinite(score) for score in scores.values()):
        msg = "Non-finite ensemble validation metric."
        raise ValueError(msg)
    return scores


def cached_coalition_features(
    topic: Path,
    image_game: ImageProblyGame,
    image_id: str,
    encoder: nn.Module,
    config: Config,
    *,
    output_dir: Path | None = None,
) -> tuple[CoalitionMatrix, torch.Tensor, Callable[[CoalitionMatrix], torch.Tensor]]:
    """Share a single encoded coalition table across models, uncertainty outputs, and plots."""
    n = image_game.n_players
    coalitions = all_coalitions(n)
    manifest: dict[str, object] = {
        "schema": 3,
        "image_id": image_id,
        "image": digest(torch.from_numpy(image_game.image.copy())),
        "regions": digest(torch.from_numpy(image_game.regions.copy())),
        "masked_reference": digest(torch.from_numpy(image_game.masked_image(coalitions[0]))),
        "runtime": _feature_runtime(encoder, config),
        "versions": {name: version(name) for name in ("torch", "torchvision", "Pillow", "shapiq")},
        "weights": str(VGG16_Weights.IMAGENET1K_V1),
    }
    payload = cached(
        (topic / "outputs" if output_dir is None else output_dir)
        / f"{image_id}_coalition_features.pt",
        manifest,
        lambda: {
            "coalitions": torch.from_numpy(coalitions),
            "features": encode_crops(
                encoder,
                (image_game.masked_image(row) for row in coalitions),
                config.feature_batch_size,
            ),
        },
    )
    np.testing.assert_array_equal(payload["coalitions"].numpy(), coalitions)
    table = payload["features"]
    if table.shape != (2**n, 4096) or not torch.isfinite(table).all():
        msg = "Invalid coalition feature cache."
        raise ValueError(msg)

    def inputs(query: CoalitionMatrix) -> torch.Tensor:
        indices = coalition_rows(query)
        return table[indices].double()

    return coalitions, table, inputs
