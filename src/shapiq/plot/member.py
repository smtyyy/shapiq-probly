"""Show variation between member explanations for each interaction."""

from __future__ import annotations

from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import PathCollection

from shapiq._members import ExplanationSummary, summarize_explanations, valid_players

from ._config import LINES, get_color
from .utils import format_labels

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from matplotlib.axes import Axes

    from shapiq.interaction_values import InteractionValues
    from shapiq.typing import InteractionTuple

__all__ = ["member_plot"]


def _summary(values: ExplanationSummary | Mapping[str, InteractionValues]) -> ExplanationSummary:
    """Apply the same alignment and validation when raw explanations are supplied."""
    return values if isinstance(values, ExplanationSummary) else summarize_explanations(values)


def member_plot(
    summary: ExplanationSummary | Mapping[str, InteractionValues],
    *,
    pairs: ExplanationSummary | Mapping[str, InteractionValues] | None = None,
    terms: Sequence[InteractionTuple] | None = None,
    feature_names: Sequence[str] | None = None,
    show_mean: bool = True,
    show_std: bool = True,
    ax: Axes | None = None,
    show: bool = False,
) -> Axes | None:
    """Compare signed member contributions to the same target on a common scale.

    Vertical offsets separate observations within each row. Blue, red and gray indicate
    negative, positive and zero scores. Up to three members have distinct marker shapes.

    Args:
        summary: Mapping from member IDs to comparable explanations, or the result of
            :func:`~shapiq.summarize_explanations`.
        pairs: Optional mapping or summary for second-order terms. This lets you compare
            singletons from one index with pairs from another (e.g. SV and k-SII).
            Use the same members, players, baselines, units and masking for both.
            Contributions from different indices should not be added together.
        terms: Ordered subset of observed player tuples. Defaults to all nonempty terms
            or, with ``pairs``, singletons from ``summary`` and pairs from ``pairs``.
        feature_names: Labels in player order. Defaults to the player indices.
        show_mean: Show the signed mean as a diamond for multiple members.
        show_std: Include the population standard deviation in each row label.
        ax: Axes to draw on. A new figure with a legend is created if omitted.
        show: Display the figure immediately.

    Returns:
        The axes unless ``show`` is true.

    Raises:
        ValueError: If explanations are incompatible or the selection is empty or invalid.
    """
    primary = _summary(summary)
    mean = primary.mean
    member_ids = primary.member_ids
    count = len(member_ids)
    # A pair summary can store the same members in a different order.
    groups = [(primary, mean, np.arange(count), None if pairs is None else 1)]
    if pairs is not None:
        secondary = _summary(pairs)
        pair_mean = secondary.mean
        positions = {name: i for i, name in enumerate(secondary.member_ids)}
        if positions.keys() != set(member_ids) or mean.n_players != pair_mean.n_players:
            msg = "Both summaries must describe the same members and players."
            raise ValueError(msg)
        order = np.array([positions[name] for name in member_ids])
        if not np.allclose(primary.baselines, secondary.baselines[order], atol=1e-12, rtol=1e-9):
            msg = "The two summaries have incompatible member baselines."
            raise ValueError(msg)
        groups.append((secondary, pair_mean, order, 2))

    sources = {}
    for group, average, rows, degree in groups:
        spread = group.std
        available = [t for t in group.terms if t and (degree is None or len(t) == degree)]
        if not available:
            msg = "Expected nonempty terms in summary, or singletons and second-order terms with pairs."
            raise ValueError(msg)
        for term in available:
            sources[term] = group, rows, average, spread[term]
    selected = list(sources if terms is None else terms)
    if (
        not selected
        or any(not valid_players(t, mean.n_players) or t not in sources for t in selected)
        or len(set(selected)) != len(selected)
    ):
        msg = "Select one or more distinct, observed nonempty terms."
        raise ValueError(msg)
    if feature_names is None:
        feature_names = [str(i) for i in range(mean.n_players)]
    if len(feature_names) != mean.n_players:
        msg = "The number of feature names must match the number of players."
        raise ValueError(msg)

    names = dict(enumerate(feature_names))
    labels, means = [], []
    points = np.empty((count, len(selected)))
    for i, term in enumerate(selected):
        group, rows, average, std = sources[term]
        points[:, i] = group.column(term)[rows]
        means.append(average[term])
        label = format_labels(names, term)
        if pairs is not None:
            label = f"{average.index} {label}"
        if show_std:
            label += f"   SD {std:.2g}"
        labels.append(label)

    new_figure = ax is None
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 0.65 * len(selected) + 1.25), layout="constrained")
    y = np.arange(len(selected))
    span = 0.2 if count <= 3 else 0.27
    offsets = np.linspace(-span, span, count) if count > 1 else np.zeros(1)
    if show_mean and count > 2:
        # Leave space for the mean even if several members have the same score.
        gap = 0.13 if count == 3 else 0.07
        offsets += np.where(offsets < 0, -gap, gap)
    for i, (name, values) in enumerate(zip(member_ids, points, strict=True)):
        ax.scatter(
            values,
            y + offsets[i],
            c=[get_color(p) if p else "0.45" for p in values],
            marker=("o", "X", "^")[i] if count <= 3 else "o",
            label=name if count <= 3 else (f"Members ({count})" if i == 0 else None),
            s=43 if count <= 3 else max(5, 72 / count),
            alpha=0.85,
            linewidths=0,
        )
    if show_mean and count > 1:
        ax.scatter(means, y, color="0.15", edgecolor="white", marker="D", s=38, label="Mean")
    for row in range(1, len(selected)):
        different_order = len(selected[row]) != len(selected[row - 1])
        ax.axhline(
            row - 0.5, color=LINES.hex if different_order else "0.93", linewidth=0.8, zorder=0
        )
    extent = np.abs(points).max()
    limit = 1.1 * extent or 1.0
    ax.set_xlim(-limit, limit)
    ax.set_yticks(y, labels)
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(len(selected) - 0.4, -0.6)
    ax.axvline(0, color="0.5", linewidth=0.8, zorder=0)
    ax.grid(axis="x", alpha=0.2)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    if new_figure:
        if not extent:
            ax.set_xticks([0])
        legend = ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1), ncols=4, frameon=False)
        # A member's sign can change between rows. Only the marker shape identifies it.
        for handle in legend.legend_handles:
            if isinstance(handle, PathCollection):
                handle.set_color("0.25")
    if show:
        plt.show()
        return None
    return ax
