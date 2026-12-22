"""Publish the Garage Solo game from verified member probabilities and exact explanations."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import tomllib
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

import numpy as np
from capture import (
    ASSETS,
    CONFIG,
    HERE,
    NATIVE_SIDE,
    ORIGINAL,
    all_coalitions,
    canonical_image,
    coalition_keys,
    parts_groups,
    snapshot_identity,
)
from probly.representation.distribution import create_categorical_distribution
from probly.representation.sample import create_sample

from shapiq import ExactComputer
from shapiq.probly import summarize_explanations
from shapiq_games.probly import ProblyGame, ProblyPredictor

if TYPE_CHECKING:
    from collections.abc import Sequence

    from shapiq import InteractionValues

RESULTS = HERE / "results"
OUTPUTS = {"P": "probability", "TU": "total", "AU": "aleatoric", "EU": "epistemic"}


def replay_game(
    n_players: int, probabilities: np.ndarray, member_ids: tuple[str, ...]
) -> ProblyGame:
    """Replay one binary label from a complete, big-endian (member, coalition) table."""
    outcomes = np.stack((1 - probabilities, probabilities), axis=-1)

    def represent(rows: np.ndarray) -> object:
        distributions = [
            create_categorical_distribution(member) for member in outcomes[:, coalition_keys(rows)]
        ]
        return create_sample(distributions, sample_axis=0)

    predictor = ProblyPredictor(represent, class_index=1, member_ids=member_ids)
    return ProblyGame(n_players, predictor, normalize=False, cache_size=probabilities.shape[1])


def exact_values(view: ProblyGame) -> tuple[InteractionValues, InteractionValues]:
    """Explain one scalar view, checking the endpoints of both efficient indices."""
    computer = ExactComputer(view)
    sv = computer(index="SV", order=1)
    pairs = computer(index="k-SII", order=2)
    for result in (sv, pairs):
        np.testing.assert_allclose(result.baseline_value, view.empty_value, atol=1e-10, rtol=0)
        np.testing.assert_allclose(
            sum(v for term, v in result.dict_values.items() if term),
            view.original_model_output - view.empty_value,
            atol=1e-9,
            rtol=0,
        )
    return sv, pairs


def member_terms(
    explanations: dict[str, InteractionValues],
    aggregate: InteractionValues,
    terms: Sequence[tuple[int, ...]],
) -> list[dict]:
    """Check linearity, then retain each signed estimate and its descriptive spread."""
    summary = summarize_explanations(explanations, implicit_zeros=True)
    np.testing.assert_allclose(
        summary.mean.baseline_value, aggregate.baseline_value, atol=1e-10, rtol=0
    )
    np.testing.assert_allclose(
        list(summary.mean.dict_values.values()),
        [aggregate[key] for key in summary.mean.dict_values],
        atol=1e-9,
        rtol=0,
    )
    return [
        {"std": summary.std[key], "values": [result[key] for result in summary.members.values()]}
        for key in terms
    ]


def explain_label(
    coalitions: np.ndarray, probabilities: np.ndarray, member_ids: tuple[str, ...]
) -> dict:
    """Compute global maps and individual contributions for one confirmed presence question."""
    players = range(coalitions.shape[1])
    game = replay_game(len(players), probabilities, member_ids)
    regions = [(i,) for i in players]
    pairs = list(combinations(players, 2))
    scores = {}
    maps = {}
    for key, output in OUTPUTS.items():
        view = game.for_output(output)
        scores[key] = view(coalitions)
        maps[key] = exact_values(view)
    np.testing.assert_allclose(scores["TU"], scores["AU"] + scores["EU"], atol=1e-10, rtol=0)
    np.testing.assert_allclose(scores["P"], probabilities.mean(axis=0), atol=1e-12, rtol=0)
    spread = {}
    for key, output in (("P", "probability"), ("AU", "entropy")):
        singles = {}
        interactions = {}
        for member in member_ids:
            view = game.for_output(output, member=member)
            singles[member], interactions[member] = exact_values(view)
        spread[key] = {
            "sv": member_terms(singles, maps[key][0], regions),
            "pairs": member_terms(interactions, maps[key][1], pairs),
            "baselines": [values.baseline_value for values in singles.values()],
        }
    return {
        "memberIds": member_ids,
        "members": probabilities.T.tolist(),
        "scores": {name: values.tolist() for name, values in scores.items()},
        "baseline": {name: values[0] for name, values in scores.items()},
        "sv": {name: [sv[key] for key in regions] for name, (sv, _) in maps.items()},
        "pairs": {
            name: [[i, j, terms[(i, j)]] for i, j in pairs] for name, (_, terms) in maps.items()
        },
        "spread": spread,
    }


def pack_game(config: dict, archive: Path) -> tuple[dict, dict]:
    """Match the original model and partition, then explain all four marginal predictions."""
    model = config["encoder"]
    scene = config["garage"]
    names = scene["names"]
    groups = parts_groups(scene["parts"], names)
    image = canonical_image(scene)
    presets = {"Empty": [], **scene["presets"], "Full image": list(range(len(names)))}
    methods = {}
    with np.load(archive, allow_pickle=False) as data:
        if data["identity"].item() != snapshot_identity(model, image, groups):
            msg = "The archive does not match the model, image or token groups."
            raise ValueError(msg)
        coalitions = data["coalitions"]
        np.testing.assert_array_equal(coalitions, all_coalitions(len(names)))
        np.testing.assert_array_equal(data["labels"], model["labels"])
        runtime = json.loads(data["feature_runtime"].item())
        for method, unit, count in (
            ("ensemble", "Head", len(model["headSeeds"])),
            ("dropout", "Draw", model["dropoutDraws"]),
        ):
            members = data[f"{method}_predictions"]
            if members.shape != (count, len(coalitions), len(model["labels"])) or not np.all(
                (members >= 0) & (members <= 1)
            ):
                msg = f"Invalid {method} member predictions."
                raise ValueError(msg)
            member_ids = tuple(f"{unit} {index + 1}" for index in range(count))
            methods[method] = {}
            for index, label in enumerate(model["labels"]):
                print(f"Explaining {label} ({method}, {count} members)", flush=True)
                methods[method][label] = explain_label(coalitions, members[:, :, index], member_ids)
    game = {
        "grid": [NATIVE_SIDE, NATIVE_SIDE],
        "tokens": groups.ravel().tolist(),
        "names": names,
        "presets": [{"name": name, "visible": ids} for name, ids in presets.items()],
        "methods": methods,
    }
    return game, runtime


def write_json(path: Path, payload: dict) -> None:
    """Write strict compact JSON so non-finite quantities cannot reach the browser."""
    path.write_text(
        json.dumps(payload, allow_nan=False, ensure_ascii=False, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )


def checked_training(report: dict, model: dict) -> dict:
    """Keep the published held-out profile bound to the fitted demo heads."""
    expected = {
        "labels": model["labels"],
        "model_id": model["model"],
        "model_revision": model["revision"],
        "head_fingerprint": model["headFingerprint"],
        "training_manifest_sha256": model["dataManifestSha256"],
        "head_seeds": model["headSeeds"],
        "mc_seed": model["dropoutSeed"],
        "mc_samples": model["dropoutDraws"],
    }
    if any(report.get(key) != value for key, value in expected.items()):
        msg = "The training report does not describe the model captured for the demo."
        raise ValueError(msg)
    test_counts = report["counts"]["test"]
    covered = set()
    for row in report["held_out_metrics"]:
        label = row["label"]
        method = row["method"]
        key = (method, label)
        if (
            key in covered
            or method not in {"ensemble", "mc_dropout"}
            or label not in model["labels"]
            or any(
                row[outcome] != test_counts[label][outcome]
                for outcome in ("positive", "negative", "unknown")
            )
            or row["log_loss_nats"] < 0
            or any(not 0 <= row[score] <= 1 for score in ("brier", "average_precision"))
        ):
            msg = f"Invalid held-out test metrics for {method}, {label}."
            raise ValueError(msg)
        covered.add(key)
    if len(covered) != 2 * len(model["labels"]):
        msg = "The training report needs a test profile for both methods and every label."
        raise ValueError(msg)
    return report


def training_profile(model: dict, report_path: Path | None, inputs_path: Path | None) -> dict:
    """Read or publish the verified test profile and exact Open Images split membership."""
    if report_path is None and inputs_path is None:
        return checked_training(
            json.loads((ASSETS / "training.json").read_text(encoding="utf-8")), model
        )
    if report_path is None or inputs_path is None:
        msg = "--training-report and --training-inputs must be supplied together."
        raise ValueError(msg)
    report = checked_training(json.loads(report_path.read_text(encoding="utf-8")), model)
    raw_inputs = inputs_path.read_bytes()
    if hashlib.sha256(raw_inputs).hexdigest() != model["dataManifestSha256"]:
        msg = "The supplied training inputs do not match the captured checkpoint."
        raise ValueError(msg)
    inputs = json.loads(raw_inputs)
    records = inputs["records"]
    splits = ("train", "validation", "test")
    if len({record["image_id"] for record in records}) != len(records) or {
        record["split"] for record in records
    } != set(splits):
        msg = "Expected disjoint official training, validation, and test photo IDs."
        raise ValueError(msg)
    return report | {
        "dataset_source": "https://storage.googleapis.com/openimages/web/download_v7.html",
        "label_ids": inputs["labels"],
        "label_sources_sha256": inputs["label_sources_sha256"],
        "image_ids": {
            split: [record["image_id"] for record in records if record["split"] == split]
            for split in splits
        },
        "interpretation": (
            "Held-out metrics describe the verified labels of this quota-sampled Open Images "
            "test subset. Unknown labels are excluded from each label's metrics. Its class "
            "frequencies and scores do not estimate population performance."
        ),
    }


def digest(path: Path) -> str:
    """Hash the original bytes, independent of JSON parsing and rendering."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pack_assets(config: dict, args: argparse.Namespace, destination: Path) -> None:
    """Stage a complete set of validated results before replacing any browser files."""
    scene = config["garage"]
    model = config["encoder"]
    training = training_profile(model, args.training_report, args.training_inputs)
    archive = args.results / "garage-parts.npz"
    game, runtime = pack_game(config, archive)
    image_path = destination / scene["image"]
    shutil.copyfile(ASSETS / scene["image"], image_path)
    game_path = destination / "garage-parts.json"
    write_json(game_path, game)
    training_path = destination / "training.json"
    write_json(training_path, training)
    provenance = {
        "image_origin": scene["credit"],
        "encoder": model,
        "feature_runtime": runtime,
        "probly_source": training["probly_source"],
        "mask_strategy": "remove",
        "member_axes": ["coalition", "member_or_draw"],
        "region_0_bit": "most significant",
        "sha256": {
            path.name: digest(path)
            for path in (ORIGINAL, args.config, archive, image_path, game_path, training_path)
        },
    }
    write_json(destination / "predictions.json", provenance)
    data = {
        "version": 3,
        "scene": {
            "image": image_path.name,
            "imageDigest": digest(image_path),
            "alt": scene["alt"],
            "credit": scene["credit"],
            "truth": scene["truth"],
        },
        "game": {"file": game_path.name, "digest": digest(game_path)},
    }
    text = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    (destination / "data.js").write_text(f"window.SHAPIQ_PROBLY = {text};\n", encoding="utf-8")


def main() -> None:
    """Write the browser files and a digest manifest from actual prediction snapshots."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--results", type=Path, default=RESULTS)
    parser.add_argument("--assets", type=Path, default=RESULTS / "web")
    parser.add_argument("--training-report", type=Path, help="Local verified held-out report.")
    parser.add_argument(
        "--training-inputs", type=Path, help="Its exact Open Images split manifest."
    )
    args = parser.parse_args()
    config = tomllib.loads(args.config.read_text(encoding="utf-8"))
    if not (args.results / "garage-parts.npz").is_file():
        parser.error("Missing garage-parts.npz. Run capture.py or restore the original archive.")
    args.assets.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.assets.parent) as temp:
        destination = Path(temp)
        pack_assets(config, args, destination)
        for file in destination.iterdir():
            file.replace(args.assets / file.name)


if __name__ == "__main__":
    main()
