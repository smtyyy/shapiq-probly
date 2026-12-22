"""Measure uncertainty games and variation among exact, aligned member explanations."""

from __future__ import annotations

import time
from dataclasses import dataclass
from itertools import combinations
from typing import TYPE_CHECKING, Literal

import numpy as np
import pandas as pd

from shapiq import InteractionValues, KernelSHAP, KernelSHAPIQ
from shapiq.probly import ExplanationSummary, summarize_explanations
from shapiq_benchmark import Benchmark
from shapiq_benchmark.metrics import error_metrics

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from numpy.typing import NDArray

    from shapiq.typing import CoalitionMatrix, FloatVector
    from shapiq_games.probly import ProblyGame

type Method = Literal["ensemble", "mc_dropout"]
METHODS: tuple[Method, ...] = ("ensemble", "mc_dropout")
AGGREGATES = ("probability", "total", "aleatoric", "epistemic")
MEMBER_MEANS = {"probability": "probability", "entropy": "aleatoric"}


@dataclass(frozen=True)
class TargetExplanation:
    """One fixed label, one masking policy and one population of model realizations."""

    games: dict[str, ProblyGame]
    scores: dict[str, FloatVector]
    exact: dict[str, dict[str, InteractionValues]]
    member_scores: dict[str, NDArray[np.float64]]
    summaries: dict[str, dict[str, ExplanationSummary]]
    quantification_s: float

    @property
    def member_ids(self) -> tuple[str, ...]:
        """Get the ordered identities of the first axis of both member score matrices."""
        return tuple(self.summaries["probability"]["SV"].members)

    def archive(self, prefix: str = "") -> dict[str, np.ndarray]:
        """Persist the member, term and coalition axes explicitly without object arrays."""
        result = {f"{prefix}member_ids": np.asarray(self.member_ids)}
        for output, summaries in self.summaries.items():
            name = f"{prefix}{output}"
            result[f"{name}_scores"] = self.member_scores[output]
            for index, summary in summaries.items():
                stem = f"{name}_{index}"
                terms = sorted(summary.std, key=lambda key: (len(key), key))
                result[f"{stem}_terms"] = np.asarray(
                    [",".join(str(i) for i in term) for term in terms]
                )
                ordered = [summary.members[key] for key in self.member_ids]
                result[f"{stem}_baselines"] = np.asarray([v.baseline_value for v in ordered])
                result[f"{stem}_values"] = np.asarray([[v[t] for t in terms] for v in ordered])
                result[f"{stem}_mean"] = np.asarray([summary.mean.dict_values[t] for t in terms])
                result[f"{stem}_std"] = np.asarray([summary.std[t] for t in terms])
        return result


def _exact(view: ProblyGame, scores: FloatVector) -> dict[str, InteractionValues]:
    """Recover every term of a complete enumeration, including exact zeros omitted in storage."""
    benchmark = Benchmark(view)
    indices = {"SV": benchmark.exact_values("SV", 1), "k-SII": benchmark.exact_values("k-SII", 2)}
    for values in indices.values():
        terms = [
            term
            for order in range(1, values.max_order + 1)
            for term in combinations(range(view.n_players), order)
        ]
        np.testing.assert_allclose(values.baseline_value, scores[0], atol=1e-9)
        np.testing.assert_allclose(
            values.baseline_value + sum(values[t] for t in terms), scores[-1], atol=1e-9
        )
    return indices


def _check_linearity(reference: InteractionValues, *parts: InteractionValues) -> None:
    terms = [
        term
        for n in range(1, reference.max_order + 1)
        for term in combinations(range(reference.n_players), n)
    ]

    def vector(v: InteractionValues) -> np.ndarray:
        return np.asarray([float(v.baseline_value), *(v[t] for t in terms)], dtype=float)

    np.testing.assert_allclose(
        vector(reference), np.stack([vector(v) for v in parts]).sum(axis=0), atol=1e-9
    )


def explain_target(game: ProblyGame, coalitions: CoalitionMatrix) -> TargetExplanation:
    """Use one scalar cache to answer both questions for a complete fixed-target game."""
    members = game.predictor.member_ids
    if not members:
        msg = "This study requires named, equally weighted model realizations."
        raise ValueError(msg)
    if (
        len(np.unique(coalitions, axis=0)) != 2**game.n_players
        or len(coalitions) != 2**game.n_players
        or coalitions[0].any()
        or not coalitions[-1].all()
    ):
        msg = "Supply all coalitions once, from the empty to the full input."
        raise ValueError(msg)
    started = time.perf_counter()
    games = {output: game.for_output(output) for output in AGGREGATES}
    scores = {output: view(coalitions) for output, view in games.items()}
    elapsed = time.perf_counter() - started
    np.testing.assert_allclose(
        scores["total"], scores["aleatoric"] + scores["epistemic"], atol=1e-10
    )
    exact = {output: _exact(view, scores[output]) for output, view in games.items()}
    for index in ("SV", "k-SII"):
        _check_linearity(
            exact["total"][index], exact["aleatoric"][index], exact["epistemic"][index]
        )

    member_scores = {}
    summaries = {}
    for output, aggregate in MEMBER_MEANS.items():
        values = {}
        rows = []
        for member in members:
            view = game.for_output(output, member=member)
            row = view(coalitions)
            rows.append(row)
            values[member] = _exact(view, row)
        member_scores[output] = np.stack(rows)
        np.testing.assert_allclose(
            member_scores[output].mean(axis=0), scores[aggregate], atol=1e-10
        )
        summaries[output] = {}
        for index in ("SV", "k-SII"):
            summary = summarize_explanations(
                {key: pair[index] for key, pair in values.items()}, implicit_zeros=True
            )
            _check_linearity(exact[aggregate][index], summary.mean)
            summaries[output][index] = summary
    return TargetExplanation(games, scores, exact, member_scores, summaries, elapsed)


def approximation_errors(
    truth: InteractionValues, estimate: InteractionValues, *, order: int
) -> dict[str, float]:
    """Compare distinct unordered terms of one order, treating roundoff below 1e-12 as zero for signs."""
    terms = list(combinations(range(truth.n_players), order))
    expected = np.array([truth[term] for term in terms])
    predicted = np.array([estimate[term] for term in terms])
    if not np.isfinite(predicted).all():
        msg = "Estimator returned non-finite attributions."
        raise ValueError(msg)
    mse = error_metrics(expected, predicted)["mse"]
    signs = np.sign(np.where(np.abs([expected, predicted]) < 1e-12, 0, [expected, predicted]))
    return {
        "mse": mse,
        "rmse": float(np.sqrt(mse)),
        "signed_error": float(np.mean(predicted - expected)),
        "sign_agreement": float(np.mean(signs[0] == signs[1])),
    }


def benchmark_view(
    view: ProblyGame,
    truth: Mapping[str, InteractionValues],
    budgets: Sequence[int],
    seeds: Sequence[int],
) -> pd.DataFrame:
    """Compare SV and pair estimates with the exact reference of this particular game."""
    rows = []
    for index, order, estimator in (("SV", 1, KernelSHAP), ("k-SII", 2, KernelSHAPIQ)):
        for budget in budgets:
            for seed in seeds:
                model = estimator(n=view.n_players, random_state=seed)
                started = time.perf_counter()
                estimate = model.approximate(budget=budget, game=view)
                elapsed = time.perf_counter() - started
                rows.append(
                    {
                        "index": index,
                        "scored_order": order,
                        "approximator": estimator.__name__,
                        "budget": budget,
                        "seed": seed,
                        "runtime_s": elapsed,
                        **approximation_errors(truth[index], estimate, order=order),
                    }
                )
    return pd.DataFrame(rows)
