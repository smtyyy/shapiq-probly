"""Pack recorded probabilities into the static probly demo using both library pipelines."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import tomllib
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, cast

import numpy as np
from capture import (
    ASSETS,
    BUDGETS,
    CONFIG,
    HERE,
    NATIVE_SIDE,
    SEEDS,
    coalition_keys,
    fine_approximator,
    fine_presets,
    parts_groups,
    rectangular_groups,
    snapshot_identity,
)
from PIL import Image
from probly.decider import categorical_from_mean
from probly.quantification import decompose
from probly.representation.distribution import (
    CategoricalDistributionSample,
    create_categorical_distribution,
)
from probly.representation.sample import create_sample

from shapiq_benchmark import Benchmark
from shapiq_games.probly import ProblyGame, ProblyPredictor

if TYPE_CHECKING:
    from typing import Literal

    from shapiq import InteractionValues

ROOT = HERE.parents[4]
GARAGE = ROOT / "examples" / "applications" / "data" / "garage_solo_predictions.npz"
RESULTS = HERE / "results"
ASSET_VERSION = 2
MEASURES = ("P", "TU", "AU", "EU")
BEFORE = [1, 7]
AFTER = [1, 2, 7]
# Member labels show five decimals in percent. All arithmetic uses the original samples.
MEMBER_DECIMALS = 7


def quantification(
    sample: CategoricalDistributionSample, labels: tuple[str, ...]
) -> dict[str, np.ndarray]:
    """Provide one per-row score for each label and probly quantity."""
    entropy = decompose(sample, base=None)
    scores = {
        "P": np.asarray(categorical_from_mean(sample).probabilities)[..., 1],
        "TU": np.asarray(entropy["total"]),
        "AU": np.asarray(entropy["aleatoric"]),
        "EU": np.asarray(entropy["epistemic"]),
    }
    return {
        f"{label}.{measure}": values[:, index]
        for index, label in enumerate(labels)
        for measure, values in scores.items()
    }


def members_quantification(members: np.ndarray, labels: tuple[str, ...]) -> dict[str, np.ndarray]:
    """Quantify marginal presence probabilities with axes (member, row, label)."""
    outcomes = np.stack((1 - members, members), axis=-1)
    sample = create_sample(
        [create_categorical_distribution(member) for member in outcomes], sample_axis=0
    )
    return quantification(cast("CategoricalDistributionSample", sample), labels)


def sampled_game(
    coalitions: np.ndarray, members: np.ndarray, labels: tuple[str, ...]
) -> ProblyGame:
    """Replay the recorded model outputs as an ordinary multi-output probabilistic game."""
    keys = coalition_keys(coalitions)
    outputs = members_quantification(members, labels)

    def replay(rows: np.ndarray) -> dict[str, np.ndarray]:
        requested = coalition_keys(rows)
        indices = np.searchsorted(keys, requested)
        if np.any(indices >= len(keys)) or not np.array_equal(keys[indices], requested):
            msg = "The game requested a coalition that was not evaluated by the model."
            raise ValueError(msg)
        return {name: values[indices] for name, values in outputs.items()}

    # Quantify the archived rows together before the game selects one scalar at a time.
    predictor = ProblyPredictor(replay, output=f"{labels[0]}.P", quantifier=lambda scores: scores)
    return ProblyGame(coalitions.shape[1], predictor, normalize=False, cache_size=len(coalitions))


def pair_terms(values: InteractionValues) -> list[list[int | float]]:
    """Store each unordered pair once."""
    return [
        [indices[0], indices[1], float(value)]
        for indices, value in values.dict_values.items()
        if len(indices) == 2
    ]


def order_vector(values: InteractionValues, order: Literal[1, 2]) -> np.ndarray:
    """Return one value per region or per unordered pair, omitting the pair diagonal."""
    array = values.get_n_order_values(order)
    if order == 2:
        return array[np.triu_indices(values.n_players, k=1)]
    return array


def stability(
    game: ProblyGame, reference: np.ndarray | None = None, *, order: Literal[1, 2] = 1
) -> tuple[InteractionValues, list[dict[str, float | int]]]:
    """Compare fixed-budget fits against an exact result or the highest-budget reference run."""
    budgets = BUDGETS if reference is None else (128, 512, 1024)
    runs = [
        (
            budget,
            seed,
            fine_approximator(game.n_players, seed, order=order).approximate(
                budget=budget, game=game
            ),
        )
        for budget in budgets
        for seed in SEEDS
    ]
    estimate = runs[-len(SEEDS)][2]
    target = order_vector(estimate, order) if reference is None else reference
    leading = np.argsort(np.abs(target))[-5:]
    rows = []
    for budget, seed, result in runs:
        fitted = order_vector(result, order)
        rows.append(
            {
                "budget": budget,
                "seed": seed,
                "rmse": float(np.sqrt(np.mean((fitted - target) ** 2))),
                "signAgreement": float(
                    np.mean(np.sign(fitted[leading]) == np.sign(target[leading]))
                ),
            }
        )
    return estimate, rows


def layout_data(
    groups: np.ndarray,
    names: list[str],
    coalitions: np.ndarray,
    methods: dict[str, np.ndarray],
    labels: tuple[str, ...],
    presets: dict[str, list[int]],
    *,
    exact: bool,
    check_approximation: bool = False,
) -> dict:
    """Run probly quantification and explain each requested view through shapiq."""
    keys = coalition_keys(coalitions)
    if not np.all(np.diff(keys) > 0) or keys[0] != 0 or keys[-1] != 2 ** len(names) - 1:
        msg = "Recorded coalitions must be sorted, unique and include the two boundary inputs."
        raise ValueError(msg)
    if exact:
        np.testing.assert_array_equal(keys, np.arange(2 ** len(names)))
        displayed = np.arange(len(keys))
    else:
        displayed = np.array(
            sorted(
                {
                    int(np.searchsorted(keys, sum(2 ** (len(names) - i - 1) for i in visible)))
                    for visible in presets.values()
                }
            )
        )
        requested = sorted({sum(2 ** (len(names) - i - 1) for i in v) for v in presets.values()})
        np.testing.assert_array_equal(keys[displayed], requested)
    packed: dict = {
        "exact": exact,
        "grid": [NATIVE_SIDE, NATIVE_SIDE],
        "tokens": groups.ravel().tolist(),
        "names": names,
        "presets": [{"name": name, "visible": visible} for name, visible in presets.items()],
        "methods": {},
    }
    if not exact:
        packed["rows"] = keys[displayed].tolist()
        packed["approximation"] = {
            "regions": {"method": "KernelSHAP", "index": "SV", "order": 1},
            "pairs": {"method": "KernelSHAP-IQ", "index": "k-SII", "order": 2},
        }
        for method_info in packed["approximation"].values():
            method_info.update(budget=BUDGETS[-1], seed=SEEDS[0])
    diagnostics = []
    for method, members in methods.items():
        if (
            members.ndim != 3
            or members.shape[1:] != (len(keys), len(labels))
            or not np.isfinite(members).all()
            or not np.all((members >= 0) & (members <= 1))
        ):
            msg = f"Invalid member probabilities for {method}."
            raise ValueError(msg)
        game = sampled_game(coalitions, members, labels)
        packed["methods"][method] = {}
        for index, label in enumerate(labels):
            scores = {}
            label_data: dict = {
                "members": members[:, displayed, index].T.round(MEMBER_DECIMALS).tolist(),
                "scores": {},
                "baseline": {},
                "sv": {},
                "pairs": {},
            }
            for measure in MEASURES:
                view = game.for_output(f"{label}.{measure}")
                values = view(coalitions)
                scores[measure] = values
                # The browser subtracts scores for arbitrary A/B masks and local pair contrasts.
                label_data["scores"][measure] = values[displayed].tolist()
                label_data["baseline"][measure] = float(values[0])
                if exact:
                    benchmark = Benchmark(view)
                    result = benchmark.exact_values("SV", order=1)
                    interactions = benchmark.exact_values("k-SII", order=2)
                else:
                    result, sv_checks = stability(view)
                    interactions, pair_checks = stability(view, order=2)
                    for order, checks in ((1, sv_checks), (2, pair_checks)):
                        diagnostics.extend(
                            {
                                "method": method,
                                "label": label,
                                "measure": measure,
                                "order": order,
                                **row,
                            }
                            for row in checks
                        )
                np.testing.assert_allclose(interactions.baseline_value, values[0], atol=1e-8)
                np.testing.assert_allclose(
                    sum(value for term, value in interactions.dict_values.items() if term),
                    values[-1] - values[0],
                    atol=1e-8 if exact else 1e-7,
                    rtol=0,
                )
                label_data["pairs"][measure] = pair_terms(interactions)
                sv = result.get_n_order_values(1)
                np.testing.assert_allclose(result.baseline_value, values[0], atol=1e-8)
                np.testing.assert_allclose(sv.sum(), values[-1] - values[0], atol=1e-7)
                label_data["sv"][measure] = sv.tolist()
                if check_approximation and measure == "EU":
                    _, diagnostics_for_view = stability(view, sv)
                    diagnostics.extend(
                        {"method": method, "label": label, "measure": measure, **row}
                        for row in diagnostics_for_view
                    )
            np.testing.assert_allclose(scores["TU"], scores["AU"] + scores["EU"], atol=1e-9)
            packed["methods"][method][label] = label_data
    if diagnostics:
        packed["diagnostics"] = {
            "budgets": sorted({row["budget"] for row in diagnostics}),
            "seeds": list(SEEDS),
            "rows": diagnostics,
        }
    return packed


def write_json(path: Path, payload: dict) -> None:
    """Write strict compact JSON so non-finite quantities cannot reach the browser."""
    path.write_text(
        json.dumps(payload, allow_nan=False, ensure_ascii=False, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )


def check_hat_comparison(game: dict) -> None:
    """Keep the published percentages and disagreement claim in the demo card accurate."""
    scores = game["methods"]["ensemble"]["Hat"]["scores"]
    masks = np.array([np.isin(np.arange(len(game["names"])), ids) for ids in (BEFORE, AFTER)])
    before, after = coalition_keys(masks)
    percentages = tuple(f"{scores['P'][row]:.1%}" for row in (before, after))
    if percentages != ("36.0%", "35.8%") or round(scores["EU"][before], 4) >= round(
        scores["EU"][after], 4
    ):
        msg = "The Hat comparison changed. Review the demo card, its image and the guided question."
        raise ValueError(msg)


def home_game(gallery: Path, model: dict) -> dict:
    """Build the same three-by-three token-removal game used in the gallery."""
    provenance = json.loads(gallery.with_suffix(".json").read_text(encoding="utf-8"))
    if (
        provenance["predictions_sha256"] != hashlib.sha256(gallery.read_bytes()).hexdigest()
        or provenance["head_fingerprint"] != model["headFingerprint"]
        or provenance["model_revision"] != model["revision"]
        or provenance["data_manifest_sha256"] != model["dataManifestSha256"]
    ):
        msg = "The gallery archive does not match the recorded reproducibility information."
        raise ValueError(msg)
    labels = tuple(model["labels"])
    with np.load(gallery, allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive["labels"], labels)
        with Image.open(ASSETS / "garage.png") as source:
            np.testing.assert_array_equal(archive["image"], np.array(source.convert("RGB")))
        mode = archive["modes"].tolist().index("remove")
        return layout_data(
            rectangular_groups(3),
            [f"Region {i}" for i in range(9)],
            archive["coalitions"],
            {
                "ensemble": archive["ensemble_predictions"][mode],
                "dropout": archive["mc_dropout_predictions"][mode],
            },
            labels,
            {"Empty": [], "Before": BEFORE, "After": AFTER, "Full image": list(range(9))},
            exact=True,
        )


def layout_entry(identifier: str, game: dict, title: str, path: Path) -> dict:
    """Publish a small entry for a lazily loaded game."""
    return {
        "id": identifier,
        "title": title,
        "file": path.name,
        "exact": game["exact"],
        "digest": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


def describe_scene(identifier: str, scene: dict, labels: tuple[str, ...]) -> dict:
    """Use null for a label that cannot be determined from the displayed scene."""
    fields = {
        key: value
        for key, value in scene.items()
        if key not in {"parts", "names", "presets", "truth"}
    }
    truth = scene["truth"]
    if set(truth) - set(labels) or any(value not in (0, 1) for value in truth.values()):
        msg = f"Invalid visual labels for scene {identifier}."
        raise ValueError(msg)
    return fields | {
        "id": identifier,
        "truth": [truth.get(label) for label in labels],
    }


def pack_scene(
    identifier: str, scene: dict, destination: Path, snapshots: Path, model: dict
) -> dict:
    """Pack the exact named groups and the measured fine-grid game where available."""
    with Image.open(ASSETS / scene["image"]) as source:
        image = np.array(source.convert("RGB"))
    layouts = []
    names = scene["names"]
    labels = tuple(model["labels"])
    for layout, title in (
        ("parts", "Named image regions"),
        ("fine", "6 by 6 grid"),
    ):
        if layout == "fine" and identifier != "garage":
            continue
        exact = layout == "parts"
        groups = parts_groups(scene["parts"], names) if exact else rectangular_groups(6)
        layout_names = names if exact else [f"Region {index}" for index in range(36)]
        presets = (
            {"Empty": [], **scene["presets"], "Full image": list(range(len(names)))}
            if exact
            else fine_presets()
        )
        with np.load(snapshots / f"{identifier}-{layout}.npz", allow_pickle=False) as archive:
            if archive["identity"].item() != snapshot_identity(model, image, groups):
                msg = f"The {identifier} {layout} snapshot does not match the image or model."
                raise ValueError(msg)
            np.testing.assert_array_equal(archive["labels"], labels)
            if (
                archive["ensemble_predictions"].shape[0] != len(model["headSeeds"])
                or archive["dropout_predictions"].shape[0] != model["dropoutDraws"]
            ):
                msg = f"The {identifier} {layout} snapshot has an unexpected number of samples."
                raise ValueError(msg)
            game = layout_data(
                groups,
                layout_names,
                archive["coalitions"],
                {
                    "ensemble": archive["ensemble_predictions"],
                    "dropout": archive["dropout_predictions"],
                },
                labels,
                presets,
                exact=exact,
                check_approximation=exact and identifier == "garage",
            )
        filename = f"{identifier}-{layout}.json"
        write_json(destination / filename, game)
        layouts.append(layout_entry(layout, game, title, destination / filename))
        print(f"Packed {filename}")
    return describe_scene(identifier, scene, labels) | {"layouts": layouts}


def pack_coverage(
    snapshot: Path, report: Path, destination: Path, scene_labels: tuple[str, ...]
) -> tuple[dict, dict]:
    """Pack the real held-out photo, repeated study results and local difference explanation."""
    study = json.loads(report.read_text(encoding="utf-8"))
    if hashlib.sha256(snapshot.read_bytes()).hexdigest() != study["predictions_sha256"]:
        msg = "The coverage predictions do not match the study report."
        raise ValueError(msg)
    if (
        hashlib.sha256((HERE / "coverage_inputs.csv").read_bytes()).hexdigest()
        != study["manifest_sha256"]
    ):
        msg = "The coverage inputs do not match the study report."
        raise ValueError(msg)
    photo = study["photo"]
    labels = ("Guitar",)
    with np.load(snapshot, allow_pickle=False) as capture:
        groups = rectangular_groups(3)
        patch_width = capture["image"].shape[0] // NATIVE_SIDE
        np.testing.assert_array_equal(capture["labels"], labels)
        np.testing.assert_array_equal(
            capture["regions"], groups.repeat(patch_width, axis=0).repeat(patch_width, axis=1)
        )
        with Image.open(ASSETS / "violin.png") as original:
            np.testing.assert_array_equal(capture["image"], np.asarray(original.convert("RGB")))
        game = layout_data(
            groups,
            [f"Region {i}" for i in range(9)],
            capture["coalitions"],
            {"limited": capture["limited_predictions"], "covered": capture["covered_predictions"]},
            labels,
            {
                "Empty": [],
                "Violin body": [4, 5],
                "Violin and bow": [3, 4, 5, 6],
                "Top row": [0, 1, 2],
                "Full image": list(range(9)),
            },
            exact=True,
        )
    limited = game["methods"]["limited"]["Guitar"]
    covered = game["methods"]["covered"]["Guitar"]
    delta = {
        "sv": (np.asarray(limited["sv"]["EU"]) - np.asarray(covered["sv"]["EU"])).tolist(),
        "baseline": limited["baseline"]["EU"] - covered["baseline"]["EU"],
        "full": limited["scores"]["EU"][-1] - covered["scores"]["EU"][-1],
    }
    np.testing.assert_allclose(sum(delta["sv"]), delta["full"] - delta["baseline"], atol=1e-8)
    game["delta"] = delta
    write_json(destination / "violin-coverage.json", game)
    write_json(destination / "coverage-study.json", study)
    scene = {
        "id": "violin",
        "title": "Violin without a guitar",
        "alt": "A musician holds a violin and bow.",
        "image": "violin.png",
        "credit": f"{photo['title']} by {photo['author']}",
        "source": photo["source_url"],
        "license": photo["license_url"],
        "truth": [0 if label == "Guitar" else None for label in scene_labels],
        "layouts": [
            layout_entry(
                "coverage", game, "Training coverage", destination / "violin-coverage.json"
            )
        ],
    }
    coverage = {
        "scene": "violin",
        "layout": "coverage",
        "methodBefore": "limited",
        "methodAfter": "covered",
        "label": "Guitar",
        "studyFile": "coverage-study.json",
    }
    return scene, coverage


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


def main() -> None:
    """Write the browser files and a digest manifest from actual prediction snapshots."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--gallery", type=Path, default=GARAGE)
    parser.add_argument("--results", type=Path, default=RESULTS)
    parser.add_argument("--assets", type=Path, default=RESULTS / "web")
    parser.add_argument("--training-report", type=Path, help="Local verified held-out report.")
    parser.add_argument(
        "--training-inputs", type=Path, help="Its exact Open Images split manifest."
    )
    args = parser.parse_args()
    config = tomllib.loads(args.config.read_text(encoding="utf-8"))
    required = [
        *(f"{name}-parts.npz" for name in config["scenes"]),
        "garage-fine.npz",
        "coverage.npz",
        "study.json",
    ]
    missing = [name for name in required if not (args.results / name).is_file()]
    if missing:
        parser.error(
            f"Missing local results in {args.results}: {', '.join(missing)}. "
            "Run coverage_study.py and capture.py or restore the original files."
        )
    args.assets.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.assets.parent) as temp:
        destination = Path(temp)
        pack_assets(config, args, destination)
        for file in destination.iterdir():
            file.replace(args.assets / file.name)


def pack_assets(config: dict, args: argparse.Namespace, destination: Path) -> None:
    """Stage a complete set of validated results before replacing any browser files."""
    for scene in config["scenes"].values():
        shutil.copyfile(ASSETS / scene["image"], destination / scene["image"])
    shutil.copyfile(ASSETS / "violin.png", destination / "violin.png")
    model = config["encoder"]
    training = training_profile(model, args.training_report, args.training_inputs)
    labels = tuple(model["labels"])
    game = home_game(args.gallery, model)
    check_hat_comparison(game)
    write_json(destination / "garage-grid.json", game)
    scenes = [
        pack_scene(identifier, specification, destination, args.results, model)
        for identifier, specification in config["scenes"].items()
    ]
    garage = next(scene for scene in scenes if scene["id"] == "garage")
    garage["layouts"].insert(
        0, layout_entry("grid", game, "3 by 3 grid", destination / "garage-grid.json")
    )
    capture_paths = [
        args.results / f"{scene['id']}-{layout['id']}.npz"
        for scene in scenes
        for layout in scene["layouts"]
        if layout["id"] != "grid"
    ]
    coverage_snapshot = args.results / "coverage.npz"
    coverage_report = args.results / "study.json"
    scene, coverage = pack_coverage(coverage_snapshot, coverage_report, destination, labels)
    scenes.append(scene)
    for scene in scenes:
        scene["imageDigest"] = hashlib.sha256(
            (destination / scene["image"]).read_bytes()
        ).hexdigest()
    coverage["digest"] = hashlib.sha256(
        (destination / "coverage-study.json").read_bytes()
    ).hexdigest()
    training_snapshot = destination / "training.json"
    write_json(training_snapshot, training)
    digests = {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in [
            args.gallery,
            *capture_paths,
            coverage_snapshot,
            coverage_report,
            training_snapshot,
        ]
    }
    write_json(destination / "predictions.json", {"sha256": digests})
    data = {
        "version": ASSET_VERSION,
        "home": {
            "scene": "garage",
            "layout": "grid",
            "before": BEFORE,
            "after": AFTER,
            "method": "ensemble",
            "label": "Hat",
            "defaultLabel": "Dog",
        },
        "scenes": scenes,
        "encoder": model,
        "coverage": coverage,
    }
    text = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    (destination / "data.js").write_text(f"window.SHAPIQ_PROBLY = {text};\n", encoding="utf-8")


if __name__ == "__main__":
    main()
