"""Quantify variation between explanations of the same target and game."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from shapiq.interaction_values import InteractionValues
from shapiq.utils.sets import powerset

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from shapiq.typing import InteractionScores


@dataclass(frozen=True, slots=True)
class MemberStatistics:
    """Aligned individual explanations and population moments for the observed terms."""

    members: dict[str, InteractionValues]
    mean: InteractionValues
    std: InteractionScores
    baseline_std: float


def valid_players(term: tuple[int, ...], n_players: int) -> bool:
    """Check all IDs before dictionary lookup, since True and 1 are equal keys."""
    return (
        isinstance(term, tuple)
        and len(set(term)) == len(term)
        and all(
            isinstance(i, int | np.integer) and not isinstance(i, bool) and 0 <= i < n_players
            for i in term
        )
    )


def member_statistics(
    members: Mapping[str, InteractionValues],
    *,
    moments: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]],
    implicit_zeros: bool = False,
) -> MemberStatistics:
    """Align comparable terms and baselines before computing their means and spreads."""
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
        for term in values.dict_values:
            if (
                not valid_players(term, reference.n_players)
                or term != tuple(sorted(term))
                or (term and not reference.min_order <= len(term) <= reference.max_order)
            ):
                msg = (
                    f"Invalid interaction {term!r}. Expected sorted, distinct player IDs in range."
                )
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
    means, spreads = moments(matrix)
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
    return MemberStatistics(
        members=dict(members),
        mean=mean,
        std=dict(zip(keys, map(float, spreads[1:]), strict=True)),
        baseline_std=float(spreads[0]),
    )
