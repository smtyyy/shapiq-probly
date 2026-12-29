"""Align explanations of the same target across models or fixed draws."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, final

import numpy as np

from shapiq.game_theory.indices import is_empty_value_the_baseline, is_index_valid
from shapiq.interaction_values import InteractionValues
from shapiq.utils.sets import powerset

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from shapiq.typing import FloatVector, InteractionScores, InteractionTuple

__all__ = ["ExplanationSummary", "summarize_explanations"]


def valid_players(term: InteractionTuple, n_players: int) -> bool:
    """Check all IDs before dictionary lookup, since True and 1 are equal keys."""
    return (
        isinstance(term, tuple)
        and all(
            isinstance(i, int | np.integer) and not isinstance(i, bool) and 0 <= i < n_players
            for i in term
        )
        and len(set(term)) == len(term)
    )


def _valid_metadata(result: InteractionValues) -> bool:
    """Reject invalid declarations even if all members share them."""
    counts = [result.n_players, result.min_order, result.max_order]
    if result.estimation_budget is not None:
        counts.append(result.estimation_budget)
    return (
        is_index_valid(result.index)
        and isinstance(result.estimated, bool | np.bool_)
        and all(
            isinstance(n, int | np.integer) and not isinstance(n, bool) and n >= 0 for n in counts
        )
        and result.min_order <= result.max_order <= result.n_players
    )


@final
@dataclass(frozen=True, slots=True, eq=False)
class ExplanationSummary:
    """Snapshot of aligned explanations returned by :func:`~shapiq.summarize_explanations`.

    Rows follow the input member IDs. Columns are sorted by interaction order and then by
    player tuple. All arrays, explanations and dictionaries returned to callers are copies.
    """

    _rows: dict[str, int]
    _columns: dict[InteractionTuple, int]
    _matrix: NDArray[np.float64]
    _mean: InteractionValues
    _std: InteractionScores
    baseline_std: float
    """Population standard deviation of the individual baselines."""

    def __repr__(self) -> str:
        """Show the index and dimensions without printing all observations."""
        return (
            f"ExplanationSummary(index={self._mean.index!r}, "
            f"n_members={len(self._rows)}, n_terms={len(self._columns)})"
        )

    @property
    def member_ids(self) -> tuple[str, ...]:
        """Member IDs in row order."""
        return tuple(self._rows)

    @property
    def terms(self) -> tuple[InteractionTuple, ...]:
        """Interaction tuples in column order, including ``()`` when stored."""
        return tuple(self._columns)

    @property
    def values(self) -> NDArray[np.float64]:
        """Signed scores of shape ``(n_members, n_terms)``."""
        return self._matrix[:, 1:].copy()

    @property
    def baselines(self) -> FloatVector:
        """One baseline per member, distinct from the empty interaction for some indices."""
        return self._matrix[:, 0].copy()

    def member(self, member_id: str) -> InteractionValues:
        """Get one explanation by ID. An unknown ID raises :exc:`KeyError`."""
        return _explanation(self._matrix[self._rows[member_id]], self._columns, self._mean)

    def column(self, term: InteractionTuple) -> FloatVector:
        """Get one score per member. An unobserved or invalid term raises :exc:`KeyError`."""
        if not valid_players(term, self._mean.n_players):
            raise KeyError(term)
        return self._matrix[:, 1 + self._columns[term]].copy()

    @property
    def mean(self) -> InteractionValues:
        """Signed mean explanation, including the mean baseline."""
        return InteractionValues.from_dict(self._mean.to_dict())

    @property
    def std(self) -> InteractionScores:
        """Population standard deviations by term. These are descriptive and non-additive."""
        return self._std.copy()


def _explanation(
    row: FloatVector, columns: dict[InteractionTuple, int], reference: InteractionValues
) -> InteractionValues:
    """Materialize one row with its own baseline and the shared explanation metadata."""
    return InteractionValues(
        row[1:],
        interaction_lookup=columns,
        baseline_value=float(row[0]),
        index=reference.index,
        n_players=int(reference.n_players),
        min_order=int(reference.min_order),
        max_order=int(reference.max_order),
        estimated=bool(reference.estimated),
        estimation_budget=None
        if reference.estimation_budget is None
        else int(reference.estimation_budget),
    )


def summarize_explanations(
    members: Mapping[str, InteractionValues], *, implicit_zeros: bool = False
) -> ExplanationSummary:
    """Compare corresponding interaction values across equally weighted models or fixed draws.

    Explain the same input, target and units with identical player definitions and masking.
    Keep each model or draw fixed across coalitions. With approximate explanations the spread
    can include estimation error.

    Args:
        members: Nonempty mapping of stable IDs to explanations with matching index, players,
            orders, estimation status and budget. Supply the same explicit terms, including
            measured zeros, in any insertion order. Each tuple must contain distinct player
            IDs in ascending order.
        implicit_zeros: Expand all declared orders only when the caller knows a complete
            exact computation omitted zero coefficients, as can happen with k-SII. Missing
            values in filtered or sparsified results cannot be recovered this way.

    Returns:
        The aligned observations, signed mean and population standard deviation
        (``ddof=0``) of the supplied members. The spread does not give confidence bounds.

    Raises:
        ValueError: If IDs, terms, metadata or scores are invalid or incompatible.
        TypeError: If the input is not a mapping of interaction values or the flag is invalid.
    """
    if not isinstance(members, Mapping):
        msg = "Expected a mapping from member IDs to InteractionValues."
        raise TypeError(msg)
    if not members:
        msg = "At least one member explanation is required."
        raise ValueError(msg)
    if not isinstance(implicit_zeros, bool | np.bool_):
        msg = "implicit_zeros must be a boolean."
        raise TypeError(msg)
    reference = next(iter(members.values()))
    for name, result in members.items():
        if not isinstance(name, str) or not name.strip():
            msg = "Member IDs must be nonempty strings."
            raise ValueError(msg)
        if not isinstance(result, InteractionValues):
            msg = f"Expected InteractionValues for member {name!r}."
            raise TypeError(msg)
        if (
            not _valid_metadata(result)
            or result.index != reference.index
            or result.n_players != reference.n_players
            or result.min_order != reference.min_order
            or result.max_order != reference.max_order
            or result.estimated != reference.estimated
            or result.estimation_budget != reference.estimation_budget
        ):
            msg = f"Incompatible explanation metadata for member {name!r}."
            raise ValueError(msg)
        scores = result.dict_values
        for term in scores:
            if (
                not valid_players(term, result.n_players)
                or term != tuple(sorted(term))
                or not result.min_order <= len(term) <= result.max_order
            ):
                msg = f"Invalid interaction {term!r} for member {name!r}."
                raise ValueError(msg)
        if result.min_order == 0 and (
            () not in scores
            or (is_empty_value_the_baseline(result.index) and scores[()] != result.baseline_value)
        ):
            msg = f"Missing or inconsistent empty interaction for member {name!r}."
            raise ValueError(msg)
        if not implicit_zeros and scores.keys() != reference.dict_values.keys():
            msg = f"Interaction keys differ for member {name!r}. Missing terms are not zeros."
            raise ValueError(msg)

    if implicit_zeros:
        if reference.estimated:
            msg = "Only complete exact results support implicit zeros."
            raise ValueError(msg)
        terms = powerset(range(reference.n_players), reference.min_order, reference.max_order)
    else:
        terms = sorted(reference.dict_values, key=lambda term: (len(term), term))
    columns = {term: i for i, term in enumerate(terms)}
    rows = {name: i for i, name in enumerate(members)}
    # Keep baselines separate from (), whose value can differ for indices such as SII.
    matrix = np.empty((len(rows), len(columns) + 1))
    for name, result in members.items():
        scores = result.dict_values
        row = np.asarray([result.baseline_value, *(scores.get(t, 0.0) for t in columns)])
        if row.dtype.kind not in "iuf" or not np.isfinite(row).all():
            msg = f"Every interaction and baseline must be finite and real for member {name!r}."
            raise ValueError(msg)
        matrix[rows[name]] = row

    means = matrix.mean(axis=0)
    spreads = matrix.std(axis=0, ddof=0)
    return ExplanationSummary(
        _rows=rows,
        _columns=columns,
        _matrix=matrix,
        _mean=_explanation(means, columns, reference),
        _std=dict(zip(columns, map(float, spreads[1:]), strict=True)),
        baseline_std=float(spreads[0]),
    )
