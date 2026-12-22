"""Show the individual exact explanations behind the measured dispersion."""

from __future__ import annotations

from itertools import combinations
from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
from experiments._shared.regions import exact_plot_values

from shapiq.plot import region_attribution_plot
from shapiq.probly import member_plot

if TYPE_CHECKING:
    from collections.abc import Sequence

    from matplotlib.figure import Figure

    from shapiq_games.vision import ViTRegionFeatures

    from .explanations import TargetExplanation


def plot_members(
    bound: ViTRegionFeatures,
    ensemble: TargetExplanation,
    dropout: TargetExplanation,
    *,
    title: str,
    compare_with: Sequence[TargetExplanation] = (),
) -> Figure:
    """Compare signed member scores and finite-population spreads on matched scales."""
    fig, axes = plt.subplot_mosaic(
        [["image", "P0", "H0"], ["image", "P1", "H1"]],
        width_ratios=(0.8, 1, 1),
        layout="constrained",
        figsize=(14.5, 9.5),
    )
    fig.suptitle(title, fontsize=14)
    region_attribution_plot(
        exact_plot_values(ensemble.exact["probability"]["SV"], 1),
        bound.regions,
        image=bound.image,
        overlay_alpha=0,
        show_region_ids=True,
        colorbar=False,
        ax=axes["image"],
    )
    axes["image"].set_title("Region IDs")
    axes["image"].text(
        0.5,
        -0.07,
        "● Individual value     ◆ Mean\nSD across observed members\n"
        "Pairs ranked by maximum SD\nacross conditions per measure",
        transform=axes["image"].transAxes,
        ha="center",
        va="top",
        fontsize=10,
        linespacing=1.5,
    )
    for column, output, label in (
        ("P", "probability", "Target probability [Δp]"),
        ("H", "entropy", "Individual entropy [nats]"),
    ):
        summaries = [analysis.summaries[output] for analysis in (ensemble, dropout, *compare_with)]
        pairs = sorted(
            combinations(range(bound.n_players), 2),
            key=lambda key: max(item["k-SII"].std[key] for item in summaries),
            reverse=True,
        )[:3]
        terms = [(i,) for i in range(bound.n_players)] + pairs
        extent = max(
            abs(values[term])
            for term in terms
            for entries in summaries
            for values in entries["SV" if len(term) == 1 else "k-SII"].members.values()
        )
        extent = max(extent, 1e-12)
        for row, (entries, method) in enumerate(
            zip(summaries[:2], ("Ensemble", "MC Dropout"), strict=True)
        ):
            ax = axes[f"{column}{row}"]
            member_plot(entries["SV"], pairs=entries["k-SII"], terms=terms, ax=ax)
            ax.tick_params(axis="y", labelsize=9)
            ax.set(
                xlabel=label,
                title=f"{method} · {len(entries['SV'].members)} members",
                xlim=(-1.08 * extent, 1.08 * extent),
            )
    return fig
