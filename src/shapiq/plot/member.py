"""Show variation between identified members for each interaction."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import numpy as np

from shapiq._members import MemberStatistics, member_statistics, valid_players
from shapiq.plot._config import LINES, get_color
from shapiq.plot.utils import format_labels

if TYPE_CHECKING:
    from collections.abc import Sequence

    from matplotlib.axes import Axes

    from shapiq.interaction_values import InteractionValues
    from shapiq.probly import ExplanationSummary

__all__ = ["member_plot"]


def _plot_data(values: ExplanationSummary | Mapping[str, InteractionValues]) -> MemberStatistics:
    """Use precomputed moments when available, otherwise compute directly with NumPy."""
    if isinstance(values, Mapping):
        return member_statistics(
            values, moments=lambda rows: (rows.mean(axis=0), rows.std(axis=0, ddof=0))
        )
    return MemberStatistics(values.members, values.mean, values.std, values.baseline_std)


def member_plot(
    summary: ExplanationSummary | Mapping[str, InteractionValues],
    *,
    pairs: ExplanationSummary | Mapping[str, InteractionValues] | None = None,
    terms: Sequence[tuple[int, ...]] | None = None,
    feature_names: Sequence[str] | None = None,
    show_mean: bool = True,
    show_std: bool = True,
    ax: Axes | None = None,
    show: bool = False,
) -> Axes | None:
    """Compare signed member contributions for the same input on a common scale.

    Each row shows all observations in member order, slightly offset to reveal ties.
    Blue and red indicate negative and positive contributions. Gray indicates zero.
    For two members the circle and cross identify the two models.

    Args:
        summary: Mapping from member IDs to comparable explanations of the same input, target
            and game. Each must store the same terms, including measured zeros. Alternatively,
            pass a summary from :func:`shapiq.probly.summarize_explanations`.
        pairs: Optional second mapping or summary supplying the pair rows, for example to show SV
            and order-two k-SII together. Use the same game, units and member identities.
        terms: Ordered subset of observed player tuples. Defaults to all nonempty terms
            in the summary, or to singletons and pairs when both summaries are supplied.
        feature_names: Optional labels in player order. Defaults to the player indices.
        show_mean: Show the signed mean as a diamond.
        show_std: Include the population standard deviation in each row label.
        ax: Axes to draw on. A new figure is created if omitted.
        show: Display the figure immediately.

    Returns:
        The axes unless show is true.

    Raises:
        ValueError: If summaries are incompatible or the selection is empty or invalid.
    """
    primary = _plot_data(summary)
    if pairs is None:
        sources = {term: primary for term in primary.std if term}
    else:
        secondary = _plot_data(pairs)
        if secondary.members.keys() != primary.members.keys() or (
            secondary.mean.n_players != primary.mean.n_players
        ):
            msg = "Both summaries must describe the same members and players."
            raise ValueError(msg)
        if not any(len(k) == 1 for k in primary.std) or not any(len(k) == 2 for k in secondary.std):
            msg = "Expected individual terms in summary and second-order terms in pairs."
            raise ValueError(msg)
        for name, result in primary.members.items():
            if not np.isclose(
                result.baseline_value, secondary.members[name].baseline_value, atol=1e-12, rtol=1e-9
            ):
                msg = f"Member {name!r} has incompatible baselines."
                raise ValueError(msg)
        sources = {term: primary for term in primary.std if len(term) == 1}
        sources.update({term: secondary for term in secondary.std if len(term) == 2})
    selected = sorted(sources, key=lambda k: (len(k), k)) if terms is None else list(terms)
    if (
        not selected
        or any(not valid_players(k, primary.mean.n_players) for k in selected)
        or len(set(selected)) != len(selected)
        or not set(selected) <= sources.keys()
    ):
        msg = "Select one or more distinct, observed nonempty terms."
        raise ValueError(msg)

    if feature_names is None:
        feature_names = [str(i) for i in range(primary.mean.n_players)]
    if len(feature_names) != primary.mean.n_players:
        msg = "The number of feature names must match the number of players."
        raise ValueError(msg)
    names = dict(enumerate(feature_names))
    if ax is None:
        _, ax = plt.subplots(figsize=(7, max(2, 0.4 * len(selected) + 1)), layout="constrained")
    labels = []
    for row, term in enumerate(selected):
        result = sources[term]
        label = format_labels(names, term)
        if pairs is not None:
            label = f"{result.mean.index} {label}"
        if show_std:
            label += f"   SD {result.std[term]:.2g}"
        labels.append(label)
        if row and len(term) != len(selected[row - 1]):
            ax.axhline(row - 0.5, color=LINES.hex, linewidth=0.8, zorder=0)

    y = np.arange(len(selected))
    count = len(primary.members)
    offsets = np.linspace(-0.2, 0.2, count) if count > 1 else np.zeros(1)
    if show_mean and count > 1:
        offsets = 0.7 * offsets + np.where(offsets < 0, -0.07, 0.07)
    for i, (name, offset) in enumerate(zip(primary.members, offsets, strict=True)):
        points = [sources[term].members[name][term] for term in selected]
        ax.scatter(
            points,
            y + offset,
            c=[get_color(p) if p else "0.45" for p in points],
            marker="x" if count == 2 and i else "o",
            label=name if count <= 2 else ("Members" if i == 0 else None),
            s=42 if count == 2 else 22,
            alpha=0.8,
            linewidths=1.6 if count == 2 and i else 0,
        )
    if show_mean and count > 1:
        means = [sources[term].mean[term] for term in selected]
        ax.scatter(means, y, color="0.15", edgecolor="white", marker="D", s=38, label="Mean")
    ax.set_yticks(y, labels)
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(len(selected) - 0.4, -0.6)
    ax.axvline(0, color="0.5", linewidth=0.8, zorder=0)
    ax.grid(axis="x", alpha=0.2)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    if show:
        plt.show()
        return None
    return ax
