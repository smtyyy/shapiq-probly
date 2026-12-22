"""Keep cached image features in binary mask order and expose exact zero terms to plots."""

from __future__ import annotations

from itertools import combinations
from typing import TYPE_CHECKING

import numpy as np

from shapiq import InteractionValues, get_explicit_subsets

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from shapiq.typing import CoalitionMatrix


def coalition_rows(query: CoalitionMatrix) -> NDArray[np.int64]:
    """Look up rows in binary mask order, with player zero as the high bit."""
    weights = 1 << np.arange(query.shape[1] - 1, -1, -1)
    return np.asarray(query, dtype=np.int64) @ weights


def all_coalitions(n_players: int) -> CoalitionMatrix:
    """Arrange shapiq's exhaustive subsets in the order used by the local feature caches."""
    subsets = get_explicit_subsets(n_players, list(range(n_players + 1)))
    return subsets[np.argsort(coalition_rows(subsets))]


def exact_plot_values(exact: InteractionValues, order: int) -> InteractionValues:
    """Materialize exact terms omitted as zeros so the heatmap distinguishes them from missing data."""
    terms = combinations(range(exact.n_players), order)
    return InteractionValues(
        {term: exact[term] for term in terms},
        index=exact.index,
        min_order=order,
        max_order=order,
        n_players=exact.n_players,
        baseline_value=exact.baseline_value,
    )
