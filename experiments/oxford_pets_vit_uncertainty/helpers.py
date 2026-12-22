"""Frozen ViT features, fitted probly heads, and Oxford masking comparisons.

The notebook keeps the scientific choices visible. These helpers reuse the existing Oxford split,
training loop, Torch cache, scalar games, exact computers, and benchmark runner.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

import numpy as np
import pandas as pd
import torch
from experiments._shared.explanations import (
    Method,
    TargetExplanation,
    benchmark_view,
    explain_target,
)
from experiments._shared.regions import all_coalitions, coalition_rows
from experiments._shared.runtime import (
    RuntimeInfo,
    digest,
)
from experiments._shared.torch_cache import load_or_compute
from probly.metrics import brier_loss_per_instance, log_loss_per_instance
from probly.representer import Sampler

from shapiq_games.probly import ImageProblyGame, ProblyGame, ProblyPredictor, torch_cpu_context

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from pathlib import Path

    from experiments._shared.oxford import (
        PreparedData,
    )
    from numpy.typing import NDArray

    from shapiq import InteractionValues
    from shapiq.typing import CoalitionMatrix, FloatVector
    from shapiq_games.vision import ViTRegionEncoder, ViTRegionFeatures

from .training import (
    Config,
    Coverage,
    FittedHeads,
    Mode,
    encoder_identity,
    mean_probabilities,
    source_image,
)

OUTPUTS = {"P": "probability", "TU": "total", "AU": "aleatoric", "EU": "epistemic"}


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
    coverage: Coverage
    method: Method
    analysis: TargetExplanation
    scores: dict[str, FloatVector]
    exact: dict[str, dict[str, InteractionValues]]
    head_quantification_s: float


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


def head_predictor(
    heads: FittedHeads,
    config: Config,
    method: Method,
    target: int,
    *,
    table: FeatureTable | None = None,
) -> ProblyPredictor:
    """Fix the model draws across masks by giving each CPU head one feature row at a time."""
    if method == "ensemble":
        model = heads.model
        representer = heads.representer
        member_ids = tuple(f"head-{seed}" for seed in config.head_seeds)
    elif method == "mc_dropout":
        model = heads.model[0]
        representer = Sampler(model, num_samples=config.mc_samples, sample_axis=0)
        member_ids = tuple(
            f"head-{config.head_seeds[0]}-mc-{config.mc_seed}-{draw}"
            for draw in range(config.mc_samples)
        )
    else:
        msg = f"Unknown uncertainty method {method!r}."
        raise ValueError(msg)
    return ProblyPredictor(
        representer,
        preprocess=table.inputs
        if table is not None
        else lambda rows: torch.from_numpy(rows).double(),
        class_index=target,
        member_ids=member_ids,
        evaluation_context=torch_cpu_context(model),
        random_state=config.mc_seed,
    )


def explain_table(
    image_id: str,
    mode: Mode,
    target: int,
    true_class: int,
    bound: ViTRegionFeatures,
    table: FeatureTable,
    heads: FittedHeads,
    config: Config,
    *,
    coverage: Coverage,
    method: Method,
) -> Explanation:
    """Share the deterministic encoder table across methods, conditions and member views."""
    predictor = head_predictor(heads, config, method, target, table=table)
    game = ProblyGame(bound.n_players, predictor, normalize=False)
    analysis = explain_target(game, table.coalitions)
    scores = {short: analysis.scores[name] for short, name in OUTPUTS.items()}
    exact = {short: analysis.exact[name] for short, name in OUTPUTS.items()}
    return Explanation(
        image_id,
        mode,
        target,
        true_class,
        bound,
        table,
        coverage,
        method,
        analysis,
        scores,
        exact,
        analysis.quantification_s,
    )


def verify_online_game(result: Explanation, heads: FittedHeads, config: Config) -> None:
    """Compare direct ViT removal or replacement with the cached feature path at three masks."""
    live = ImageProblyGame.from_features(
        result.bound, head_predictor(heads, config, result.method, result.target), normalize=False
    )
    positions = [0, len(result.table.coalitions) // 2, -1]
    masks = result.table.coalitions[positions]
    for output, values in result.analysis.scores.items():
        np.testing.assert_allclose(live.for_output(output)(masks), values[positions], atol=2e-6)
    for output, rows in result.analysis.member_scores.items():
        for i, member in enumerate(result.analysis.member_ids):
            np.testing.assert_allclose(
                live.for_output(output, member=member)(masks), rows[i, positions], atol=2e-6
            )


def approximation_benchmarks(reference: Explanation, config: Config) -> pd.DataFrame:
    """Pair all estimators by seed, comparing each head only with its own exact reference."""
    if reference.method != "ensemble":
        msg = "Use an ensemble for the per-head numerical control."
        raise ValueError(msg)
    target = reference.analysis
    frames = [
        benchmark_view(
            target.games[output], target.exact[output], config.budgets, config.benchmark_seeds
        ).assign(measure=output, member_id="aggregate")
        for output in ("epistemic", "probability")
    ]
    for member in target.member_ids:
        view = target.games["probability"].for_output("probability", member=member)
        truth = {
            index: summary.members[member]
            for index, summary in target.summaries["probability"].items()
        }
        frames.append(
            benchmark_view(view, truth, config.budgets, config.benchmark_seeds).assign(
                measure="probability", member_id=member
            )
        )
    result = pd.concat(frames, ignore_index=True)
    result["units"] = np.where(result["measure"] == "probability", "delta p", "nats")
    return result.assign(
        image_id=reference.image_id,
        target_class=reference.target,
        mode=reference.mode,
        coverage=reference.coverage,
        method=reference.method,
    )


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
        "modes": list(config.modes),
        "image_ids": [data["identities"]["test"][index] for index in indices],
        "coalitions": coalitions.astype(int).tolist(),
        "labels": data["labels"]["test"][list(indices)].tolist(),
    }

    def compute() -> Mapping[str, object]:
        rows = []
        for index in indices:
            image = source_image(data, "test", index)
            teacher = mean_probabilities(heads, torch.from_numpy(encoder.encode_images([image])))[0]
            for mode in config.modes:
                bound = bind_mode(encoder, image, mode, config.grid)
                for count in range(bound.n_players + 1):
                    query = coalitions[coalitions.sum(axis=1) == count]
                    mask_ids = coalition_rows(query)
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
                            "mask_id": int(mask_ids[row]),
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
