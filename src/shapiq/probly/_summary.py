"""Quantify variation between explanations of the same target and game."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from shapiq.interaction_values import InteractionValues
from shapiq.utils.sets import powerset

if TYPE_CHECKING:
    from collections.abc import Mapping

    from probly.representation.sample import Sample

    from shapiq.typing import InteractionScores


@dataclass(frozen=True, slots=True)
class ExplanationSummary:
    """Descriptive statistics over equally weighted, identified explanations.

    Attributes:
        members: The individual explanations keyed by model or draw ID, with their own baselines.
        mean: Mean signed explanation, including the mean baseline.
        std: Population standard deviation of each observed term, keyed by player tuple.
            These nonnegative dispersions are neither additive attributions nor confidence bounds.
        baseline_std: Population standard deviation of the individual baselines.
    """

    members: dict[str, InteractionValues]
    mean: InteractionValues
    std: InteractionScores
    baseline_std: float


def _sample(rows: np.ndarray) -> Sample[np.ndarray]:
    """Keep the optional dependency out of the regular shapiq import path."""
    try:
        from probly.representation.sample import create_sample
    except ModuleNotFoundError as error:
        if error.name != "probly":
            raise
        msg = "Install shapiq[probly] to summarize explanations."
        raise ImportError(msg) from error
    return create_sample(rows, sample_axis=0)


def summarize_explanations(
    members: Mapping[str, InteractionValues], *, implicit_zeros: bool = False
) -> ExplanationSummary:
    """Compare corresponding interaction values across models or fixed draws.

    Each member must explain the same target, units, player definitions and masking policy.
    Keep one model realization fixed across all coalitions. For approximate explanations,
    differences can include numerical error. Use an exact reference to isolate model variation.

    Args:
        members: Nonempty mapping from stable member IDs to explanations of the same index
            and orders. All explanations must explicitly contain the same terms, including
            measured zeros. Player IDs within each term must be sorted and distinct.
            The insertion order of the terms may differ.
        implicit_zeros: Reconstruct omitted zeros across all declared orders. Use only for
            complete results such as full exact k-SII games, whose aggregation omits zero
            coefficients. Never enable this for filtered or sparsified explanations.

    Returns:
        The individual results, mean explanation and empirical spread (ddof=0). The member axis
        describes the supplied finite ensemble or sample.

    Raises:
        ValueError: If IDs, terms, metadata or scores are invalid or incompatible.
        TypeError: If a member is not an InteractionValues object.
        ImportError: If the optional probly dependency is missing.
    """
    if not members:
        msg = "At least one member explanation is required."
        raise ValueError(msg)
    reference = next(iter(members.values()))
    if not isinstance(reference, InteractionValues):
        msg = "Expected InteractionValues for every member."
        raise TypeError(msg)
    keys = tuple(reference.dict_values)
    if implicit_zeros:
        keys = tuple(
            powerset(
                range(reference.n_players),
                min_size=reference.min_order,
                max_size=reference.max_order,
            )
        )
    for term in keys:
        if (
            not isinstance(term, tuple)
            or any(
                not isinstance(i, int | np.integer)
                or isinstance(i, bool)
                or not 0 <= i < reference.n_players
                for i in term
            )
            or term != tuple(sorted(set(term)))
            or (term and not reference.min_order <= len(term) <= reference.max_order)
        ):
            msg = f"Invalid interaction {term!r}. Expected sorted, distinct player IDs in range."
            raise ValueError(msg)
    key_set = set(keys)
    rows = []
    for member, values in members.items():
        if not isinstance(member, str) or not member.strip():
            msg = "Member IDs must be nonempty strings."
            raise ValueError(msg)
        if not isinstance(values, InteractionValues):
            msg = f"Expected InteractionValues for member {member!r}."
            raise TypeError(msg)
        if (
            values.index != reference.index
            or values.n_players != reference.n_players
            or values.min_order != reference.min_order
            or values.max_order != reference.max_order
            or values.estimated != reference.estimated
            or values.estimation_budget != reference.estimation_budget
        ):
            msg = f"Incompatible explanation metadata for member {member!r}."
            raise ValueError(msg)
        if implicit_zeros and not values.dict_values.keys() <= key_set:
            msg = f"Term outside the declared orders for member {member!r}."
            raise ValueError(msg)
        if not implicit_zeros and values.dict_values.keys() != key_set:
            msg = f"Interaction keys differ for member {member!r}. Missing terms are not zeros."
            raise ValueError(msg)
        rows.append([values.baseline_value, *(values[k] for k in keys)])

    matrix = np.asarray(rows, dtype=float)
    if not np.isfinite(matrix).all():
        msg = "Every interaction and baseline must be finite."
        raise ValueError(msg)
    sample = _sample(matrix)
    means = sample.sample_mean()
    spreads = sample.sample_std(ddof=0)
    mean = InteractionValues(
        dict(zip(keys, map(float, means[1:]), strict=True)),
        index=reference.index,
        n_players=reference.n_players,
        min_order=reference.min_order,
        max_order=reference.max_order,
        baseline_value=float(means[0]),
        estimated=reference.estimated,
        estimation_budget=reference.estimation_budget,
    )
    return ExplanationSummary(
        members=dict(members),
        mean=mean,
        std=dict(zip(keys, map(float, spreads[1:]), strict=True)),
        baseline_std=float(spreads[0]),
    )
