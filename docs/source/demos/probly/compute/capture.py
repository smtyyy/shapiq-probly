"""Record real per-member probabilities for the documentation's ViT games."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
import tomllib
from importlib.metadata import distribution, version
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, cast

import numpy as np
from PIL import Image
from probly.representation.distribution import CategoricalDistributionSample
from probly.representer import Sampler, representer
from probly.transformation import ensemble

import shapiq
from shapiq_games.probly import torch_cpu_context

if TYPE_CHECKING:
    from collections.abc import Callable
    from typing import Literal

    from probly.representation.distribution import CategoricalDistribution
    from torch import Tensor, nn

    from shapiq_games.vision import ViTRegionEncoder

HERE = Path(__file__).resolve().parent
ASSETS = HERE.parent / "assets"
CONFIG = HERE / "scenes.toml"
GALLERY_IMAGE = HERE.parents[4] / "examples" / "applications" / "data" / "garage_solo.png"
NATIVE_SIDE = 12
BUDGETS = (1024, 4096)
SEEDS = (0, 1, 2)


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


def rectangular_groups(side: int) -> np.ndarray:
    """Return row-major region IDs on the native token grid."""
    width = NATIVE_SIDE // side
    return np.arange(side**2).reshape(side, side).repeat(width, axis=0).repeat(width, axis=1)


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


def fine_presets() -> dict[str, list[int]]:
    """Predeclare known areas of the 6 by 6 model input for direct inspection."""
    return {
        "Empty": [],
        "Face and hat area": [2, 3, 4, 8, 9, 10, 15, 16],
        "Guitar area": [16, 17, 19, 20, 21, 22, 23, 25, 26, 27],
        "Full image": list(range(36)),
    }


def fine_approximator(
    players: int, seed: int, *, order: Literal[1, 2]
) -> shapiq.KernelSHAP | shapiq.KernelSHAPIQ:
    """Construct the same seeded estimator for collecting and explaining sampled inputs."""
    if order == 2:
        return shapiq.KernelSHAPIQ(n=players, max_order=2, index="k-SII", random_state=seed)
    return shapiq.KernelSHAP(n=players, random_state=seed)


def sampled_coalitions() -> np.ndarray:
    """Collect the query sets for the fine-grid main effects and interactions."""
    players = 36
    queries = []

    def record(coalitions: np.ndarray) -> np.ndarray:
        queries.append(coalitions)
        return np.zeros(len(coalitions))

    for order in (1, 2):
        for budget in BUDGETS:
            for seed in SEEDS:
                fine_approximator(players, seed, order=order).approximate(
                    budget=budget, game=record
                )
    queries.extend(
        np.isin(np.arange(players), visible)[None, :] for visible in fine_presets().values()
    )
    rows = np.unique(np.concatenate(queries), axis=0)
    return rows[np.argsort(coalition_keys(rows))]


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


def export_gallery(snapshot: Path, model: dict, directory: Path) -> None:
    """Write the same three-by-three token-removal predictions for Sphinx-Gallery."""
    directory.mkdir(parents=True, exist_ok=True)
    image_path = ASSETS / "garage.png"
    original = directory / GALLERY_IMAGE.name
    if not original.is_file():
        original.write_bytes(GALLERY_IMAGE.read_bytes())
    with Image.open(image_path) as source:
        image = np.array(source.convert("RGB"))
        canonical_size = source.size
    with Image.open(original) as source:
        canonical = source.convert("RGB").resize(canonical_size, Image.Resampling.BILINEAR)
        if not np.array_equal(image, np.asarray(canonical)):
            msg = f"{original} does not show the canonical Garage image."
            raise ValueError(msg)
    groups = rectangular_groups(3)
    native_patch_size = image.shape[0] // NATIVE_SIDE
    with np.load(snapshot, allow_pickle=False) as archive:
        if archive["identity"].item() != snapshot_identity(model, image, groups):
            msg = "The gallery snapshot must be the canonical three-by-three Garage game."
            raise ValueError(msg)
        np.testing.assert_array_equal(archive["labels"], model["labels"])
        modes = ["remove"]
        provenance = {
            "schema_version": 1,
            "image_sha256": hashlib.sha256(original.read_bytes()).hexdigest(),
            "image_id": "garage_solo",
            "model_id": model["model"],
            "model_revision": model["revision"],
            "data_manifest_sha256": model["dataManifestSha256"],
            "head_fingerprint": model["headFingerprint"],
            "head_seeds": model["headSeeds"],
            "mc_head_seed": model["headSeeds"][0],
            "mc_seed": model["dropoutSeed"],
            "mc_samples": model["dropoutDraws"],
            "modes": modes,
            "labels": model["labels"],
            "gallery_image_origin": "AI-generated with ImageGen",
            "prediction_axes": ["mode", "model_member_or_mc_draw", "coalition", "label"],
            "feature_runtime": json.loads(archive["feature_runtime"].item()),
            "probly_source": json.loads(
                distribution("probly").read_text("direct_url.json") or "{}"
            ),
        }
        name = "garage_solo_predictions.npz"
        with TemporaryDirectory(dir=directory) as folder:
            staged = Path(folder) / name
            np.savez_compressed(
                staged,
                image=image,
                regions=groups.repeat(native_patch_size, axis=0).repeat(native_patch_size, axis=1),
                coalitions=archive["coalitions"],
                modes=np.asarray(modes),
                labels=archive["labels"],
                ensemble_predictions=archive["ensemble_predictions"][None, ...],
                mc_dropout_predictions=archive["dropout_predictions"][None, ...],
            )
            provenance["predictions_sha256"] = hashlib.sha256(staged.read_bytes()).hexdigest()
            staged_provenance = staged.with_suffix(".json")
            staged_provenance.write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
            staged.replace(directory / name)
            staged_provenance.replace((directory / name).with_suffix(".json"))


def main() -> None:
    """Capture the requested scenes with the pinned ViT and supplied heads."""
    import torch

    from shapiq_games.vision import ViTRegionEncoder

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--heads", type=Path, help="Local fitted-head checkpoint.")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--output", type=Path, default=HERE / "results")
    parser.add_argument("--feature-dir", type=Path, help="Feature cache independent of the heads.")
    parser.add_argument("--features-only", action="store_true", help="Encode without a checkpoint.")
    parser.add_argument(
        "--gallery-directory", type=Path, help="Export the captured Garage grid to this directory."
    )
    parser.add_argument("--scene", action="append")
    parser.add_argument("--layout", action="append", choices=("grid", "parts", "fine"))
    args = parser.parse_args()
    if args.heads is None and not args.features_only:
        parser.error("--heads is required unless only recording features.")
    if args.gallery_directory is not None and (
        (args.scene and "garage" not in args.scene) or (args.layout and "grid" not in args.layout)
    ):
        parser.error("Gallery export requires the Garage scene and grid layout.")
    if args.features_only and args.gallery_directory is not None:
        parser.error("Gallery export requires a captured prediction table.")
    config = tomllib.loads(args.config.read_text(encoding="utf-8"))
    model = config["encoder"]
    if args.scene and set(args.scene) - config["scenes"].keys():
        parser.error(f"Choose a scene in {list(config['scenes'])}.")
    if args.scene and "garage" not in args.scene and args.layout and "parts" not in args.layout:
        parser.error("Only Garage Solo supports the grid and fine layouts.")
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

    heads = None if args.features_only else load_heads(args.heads, model)
    for scene in args.scene or config["scenes"]:
        specification = config["scenes"][scene]
        with Image.open(ASSETS / specification["image"]) as source:
            image = np.array(source.convert("RGB"))
        for layout in args.layout or ("grid", "parts", "fine"):
            if layout != "parts" and scene != "garage":
                continue
            if layout == "grid":
                groups, coalitions = rectangular_groups(3), all_coalitions(9)
            elif layout == "parts":
                groups = parts_groups(specification["parts"], specification["names"])
                coalitions = all_coalitions(len(specification["names"]))
            else:
                groups, coalitions = rectangular_groups(6), sampled_coalitions()
            name = f"{scene}-{layout}.npz"
            path = args.output / name
            identity = snapshot_identity(model, image, groups)
            if heads is not None and path.exists():
                with np.load(path, allow_pickle=False) as previous:
                    if "identity" not in previous or previous["identity"].item() != identity:
                        msg = (
                            f"{path} belongs to a different capture. Choose another output folder."
                        )
                        raise ValueError(msg)
                    np.testing.assert_array_equal(previous["coalitions"], coalitions)
                    np.testing.assert_array_equal(previous["labels"], model["labels"])
                print(f"{path.name}: verified")
                continue
            features, runtime = saved_features(
                encoder, feature_dir / name, model, image, groups, coalitions, device
            )
            if heads is not None:
                capture(heads, path, features, coalitions, model, identity, runtime)
    if args.gallery_directory is not None:
        export_gallery(args.output / "garage-grid.npz", model, args.gallery_directory)


if __name__ == "__main__":
    main()
