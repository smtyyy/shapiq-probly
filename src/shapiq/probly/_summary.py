"""Quantify variation between explanations of the same target and game."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import TYPE_CHECKING, final

from shapiq._members import MemberStatistics, member_statistics

if TYPE_CHECKING:
    from collections.abc import Mapping

    import numpy as np

    from shapiq.interaction_values import InteractionValues
    from shapiq.typing import InteractionScores


@final
@dataclass(frozen=True, slots=True)
class ExplanationSummary:
    """Snapshot of equally weighted explanations and their descriptive statistics.

    Use :func:`summarize_explanations` to construct a summary. Changes to the inputs or to
    returned copies cannot change the stored observations, their mean or their spread.
    """

    _data: MemberStatistics

    @property
    def members(self) -> dict[str, InteractionValues]:
        """Copies of the explanations keyed by model or draw ID, with individual baselines."""
        return deepcopy(self._data.members)

    @property
    def mean(self) -> InteractionValues:
        """Copy of the signed mean explanation, including the mean baseline."""
        return deepcopy(self._data.mean)

    @property
    def std(self) -> InteractionScores:
        """Population standard deviation by term, not additive scores or confidence bounds."""
        return self._data.std.copy()

    @property
    def baseline_std(self) -> float:
        """Population standard deviation of the baselines."""
        return self._data.baseline_std


def _moments(rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Keep the optional dependency out of the regular shapiq import path."""
    try:
        from probly.representation.sample import create_sample
    except ModuleNotFoundError as error:
        if error.name != "probly":
            raise
        msg = "Install shapiq[probly] to summarize explanations."
        raise ImportError(msg) from error
    sample = create_sample(rows, sample_axis=0)
    return sample.sample_mean(), sample.sample_std(ddof=0)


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
    data = member_statistics(
        deepcopy(dict(members)), moments=_moments, implicit_zeros=implicit_zeros
    )
    return ExplanationSummary(data)
