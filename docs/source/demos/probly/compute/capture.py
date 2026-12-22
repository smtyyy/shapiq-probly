"""Record real per-member probabilities for the Garage Solo demo."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
import tomllib
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, cast

import numpy as np
from PIL import Image
from probly.representation.distribution import CategoricalDistributionSample
from probly.representer import Sampler, representer
from probly.transformation import ensemble

from shapiq_games.probly import torch_cpu_context

if TYPE_CHECKING:
    from collections.abc import Callable

    from probly.representation.distribution import CategoricalDistribution
    from torch import Tensor, nn

    from shapiq_games.vision import ViTRegionEncoder

HERE = Path(__file__).resolve().parent
ASSETS = HERE.parent / "assets"
CONFIG = HERE / "scenes.toml"
ORIGINAL = HERE / "garage_solo.png"
NATIVE_SIDE = 12


def canonical_image(scene: dict) -> np.ndarray:
    """Verify that the displayed 384-pixel model input is the resized source PNG."""
    with Image.open(ORIGINAL) as source:
        expected = source.convert("RGB").resize((384, 384), Image.Resampling.BILINEAR)
    with Image.open(ASSETS / scene["image"]) as source:
        image = np.array(source.convert("RGB"))
    if not np.array_equal(image, np.asarray(expected)):
        msg = "The displayed image does not match the canonical Garage Solo input."
        raise ValueError(msg)
    return image


def make_head(hidden_size: int, dropout: float, n_labels: int) -> nn.Sequential:
    """Create one head whose probabilities represent separate binary labels."""
    import torch
    from torch import nn

    class BinaryLogits(nn.Module):
        """Keep the absence and presence outcomes for each marginal label."""

        def forward(self, logits: Tensor) -> Tensor:
            """Append a binary outcome axis."""
            return torch.stack((torch.zeros_like(logits), logits), dim=-1)

    return nn.Sequential(
        nn.Linear(768, hidden_size),
        nn.ReLU(),
        nn.Dropout(dropout),
        nn.Linear(hidden_size, n_labels),
        BinaryLogits(),
    )


def load_heads(checkpoint_path: Path, model: dict) -> nn.ModuleList:
    """Restore a checkpoint with the same encoder, labels and seeds as the demo."""
    import torch

    if not checkpoint_path.is_file():
        msg = (
            f"Missing four-label heads at {checkpoint_path}. "
            "Restore the matching checkpoint or run train_heads.py and recapture the demo."
        )
        raise FileNotFoundError(msg)
    snapshot = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    config = snapshot["manifest"]
    expected = {
        "labels": model["labels"],
        "model_id": model["model"],
        "model_revision": model["revision"],
        "head_seeds": model["headSeeds"],
        "mc_seed": model["dropoutSeed"],
        "mc_samples": model["dropoutDraws"],
        "training_manifest_sha256": model["dataManifestSha256"],
    }
    for key, value in expected.items():
        if config.get(key) != value:
            msg = f"The checkpoint's {key} does not match the recorded demo configuration."
            raise ValueError(msg)
    if len(snapshot["checkpoints"]) != len(model["headSeeds"]):
        msg = "The checkpoint has an unexpected number of fitted heads."
        raise ValueError(msg)
    head = make_head(config["hidden_size"], config["dropout"], len(model["labels"]))
    heads = cast(
        "nn.ModuleList",
        ensemble(
            head,
            num_members=len(snapshot["checkpoints"]),
            reset_params=False,
            # The probly backend dispatcher adds this keyword at runtime.
            predictor_type="logit_classifier",  # ty: ignore[unknown-argument]
        ),
    )
    for member, checkpoint in zip(heads, snapshot["checkpoints"], strict=True):
        member.load_state_dict(checkpoint["state"])
    heads = heads.double().eval()
    if checkpoint_fingerprint(heads) != model["headFingerprint"]:
        msg = "The fitted heads do not match the recorded fingerprint in scenes.toml."
        raise ValueError(msg)
    return heads


def checkpoint_fingerprint(heads: nn.ModuleList) -> str:
    """Identify the fitted float32 parameters independently of checkpoint serialization."""
    hashes = {}
    for name, value in heads.state_dict().items():
        array = value.detach().cpu().float().contiguous().numpy()
        header = f"{array.dtype}:{array.shape}:".encode()
        hashes[name] = hashlib.sha256(header + array.tobytes()).hexdigest()
    return hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()


def snapshot_identity(model: dict, image: np.ndarray, groups: np.ndarray) -> str:
    """Identify the fixed model, canonical input and token partition of a capture."""
    return json.dumps(
        {
            "schema": 1,
            "mask": "remove",
            "encoder": model,
            "image": hashlib.sha256(image.tobytes()).hexdigest(),
            "groups": groups.tolist(),
        },
        sort_keys=True,
    )


def parts_groups(rows: list[str], names: list[str]) -> np.ndarray:
    """Load a checked token partition with contiguous IDs."""
    partition = np.asarray([[int(value, 36) for value in row] for row in rows])
    if partition.shape != (NATIVE_SIDE, NATIVE_SIDE) or not np.array_equal(
        np.unique(partition), np.arange(len(names))
    ):
        msg = "The region partition must use one of the named regions for every native token."
        raise ValueError(msg)
    return partition


def coalition_keys(coalitions: np.ndarray) -> np.ndarray:
    """Encode rows of Boolean players as big-endian unsigned coalition IDs."""
    return coalitions @ (1 << np.arange(coalitions.shape[1] - 1, -1, -1))


def all_coalitions(players: int) -> np.ndarray:
    """Return all coalitions in order of their coalition IDs."""
    return (np.arange(2**players)[:, None] >> np.arange(players - 1, -1, -1) & 1).astype(bool)


def probabilities(sample: object) -> np.ndarray:
    """Read presence probabilities from an unweighted categorical sample."""
    if not isinstance(sample, CategoricalDistributionSample) or sample.is_weighted:
        msg = "Expected an unweighted sample of categorical predictions."
        raise ValueError(msg)
    distribution = cast("CategoricalDistribution", sample.samples)
    values = cast("Tensor", distribution.probabilities)
    return values[..., 1].detach().cpu().numpy()


def predict(
    heads: nn.ModuleList, features: np.ndarray, *, seed: int, draws: int
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate the same fixed ensemble and dropout draws on each encoded coalition."""
    import torch

    tensor = torch.from_numpy(features).double()
    predict_ensemble = cast("Callable[[Tensor], object]", representer(heads, sample_axis=0))
    first = heads[0]
    predict_dropout = cast(
        "Callable[[Tensor], object]", Sampler(first, num_samples=draws, sample_axis=0)
    )
    context = torch_cpu_context(first)
    with torch.inference_mode():
        ensemble_members = probabilities(predict_ensemble(tensor))
        dropout_members = []
        for row in tensor.split(1):
            with context(seed):
                dropout_members.append(probabilities(predict_dropout(row)))
    return ensemble_members, np.concatenate(dropout_members, axis=1)


def feature_identity(
    model: dict, image: np.ndarray, groups: np.ndarray, coalitions: np.ndarray
) -> str:
    """Identify a feature table independently of the trained heads."""
    return json.dumps(
        {
            "schema": 1,
            "mask": "remove",
            "model": model["model"],
            "revision": model["revision"],
            "image": hashlib.sha256(image.tobytes()).hexdigest(),
            "groups": groups.tolist(),
            "coalitions": hashlib.sha256(coalitions.tobytes()).hexdigest(),
        },
        sort_keys=True,
    )


def saved_features(
    encoder: Callable[[], ViTRegionEncoder],
    path: Path,
    model: dict,
    image: np.ndarray,
    groups: np.ndarray,
    coalitions: np.ndarray,
    device: str,
) -> tuple[np.ndarray, str]:
    """Read or compute the same canonical features for any set of heads."""
    identity = feature_identity(model, image, groups, coalitions)
    if path.exists():
        with np.load(path, allow_pickle=False) as previous:
            if previous["identity"].item() != identity:
                msg = (
                    f"{path} belongs to a different feature table. Choose another cache directory."
                )
                raise ValueError(msg)
            features = previous["features"]
            if features.shape != (len(coalitions), 768) or not np.isfinite(features).all():
                msg = f"{path} has invalid coalition features."
                raise ValueError(msg)
            return features, str(previous["feature_runtime"].item())

    started = time.perf_counter()
    bound = encoder().bind(image, grid=(NATIVE_SIDE, NATIVE_SIDE), mask_strategy="remove")
    if not np.array_equal(bound.image, image):
        msg = "The displayed image must be the exact canonical model input."
        raise ValueError(msg)
    features = bound(coalitions[:, groups.ravel()])
    runtime = json.dumps(
        {"device": device, "torch": version("torch"), "transformers": version("transformers")},
        sort_keys=True,
    )
    with TemporaryDirectory(dir=path.parent) as folder:
        staging = Path(folder) / path.name
        np.savez(
            staging,
            features=features,
            identity=np.asarray(identity),
            feature_runtime=np.asarray(runtime),
        )
        staging.replace(path)
    print(
        f"{path.name}: encoded {len(coalitions)} coalitions in {time.perf_counter() - started:.1f} s"
    )
    return features, runtime


def capture(
    heads: nn.ModuleList,
    path: Path,
    features: np.ndarray,
    coalitions: np.ndarray,
    model: dict,
    identity: str,
    runtime: str,
) -> None:
    """Save model predictions with the provenance of the feature evaluation."""
    started = time.perf_counter()
    ensemble_members, dropout_members = predict(
        heads, features, seed=model["dropoutSeed"], draws=model["dropoutDraws"]
    )
    labels = model["labels"]
    for samples, count in (
        (ensemble_members, len(model["headSeeds"])),
        (dropout_members, model["dropoutDraws"]),
    ):
        expected = (count, len(coalitions), len(labels))
        if (
            samples.shape != expected
            or not np.isfinite(samples).all()
            or not np.all((samples >= 0) & (samples <= 1))
        ):
            msg = f"Expected probability samples of shape {expected}."
            raise ValueError(msg)
    with TemporaryDirectory(dir=path.parent) as folder:
        staging = Path(folder) / path.name
        np.savez_compressed(
            staging,
            coalitions=coalitions,
            ensemble_predictions=ensemble_members,
            dropout_predictions=dropout_members,
            labels=np.asarray(labels),
            identity=np.asarray(identity),
            feature_runtime=np.asarray(runtime),
        )
        staging.replace(path)
    print(f"{path.name}: {len(coalitions)} coalitions in {time.perf_counter() - started:.1f} s")


def main() -> None:
    """Capture all named-region selections with the pinned ViT and supplied heads."""
    import torch

    from shapiq_games.vision import ViTRegionEncoder

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--heads", type=Path, help="Local fitted-head checkpoint.")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--output", type=Path, default=HERE / "results")
    parser.add_argument("--feature-dir", type=Path, help="Feature cache independent of the heads.")
    parser.add_argument("--features-only", action="store_true", help="Encode without a checkpoint.")
    args = parser.parse_args()
    if args.heads is None and not args.features_only:
        parser.error("--heads is required unless only recording features.")
    config = tomllib.loads(args.config.read_text(encoding="utf-8"))
    model = config["encoder"]
    args.output.mkdir(parents=True, exist_ok=True)
    feature_dir = args.feature_dir or args.output / "features"
    feature_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    device = args.device
    if device == "auto":
        device = (
            "cuda"
            if torch.cuda.is_available()
            else "mps"
            if torch.backends.mps.is_available()
            else "cpu"
        )
    live_encoder: ViTRegionEncoder | None = None

    def encoder() -> ViTRegionEncoder:
        nonlocal live_encoder
        if live_encoder is None:
            live_encoder = ViTRegionEncoder.from_pretrained(
                model["model"], revision=model["revision"], device=device, batch_size=16
            )
        return live_encoder

    scene = config["garage"]
    image = canonical_image(scene)
    groups = parts_groups(scene["parts"], scene["names"])
    coalitions = all_coalitions(len(scene["names"]))
    path = args.output / "garage-parts.npz"
    features, runtime = saved_features(
        encoder, feature_dir / path.name, model, image, groups, coalitions, device
    )
    if not args.features_only:
        heads = load_heads(args.heads, model)
        identity = snapshot_identity(model, image, groups)
        capture(heads, path, features, coalitions, model, identity, runtime)


if __name__ == "__main__":
    main()
