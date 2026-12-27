"""
Regions and pairwise interactions
==================================

:func:`~shapiq.plot.region_attribution_plot` shows first-order contributions at their
spatial locations, optionally over an aligned image.
:func:`~shapiq.plot.interaction_heatmap_plot` shows the pairwise interactions for
a single explanation and works with any named features. Both plots take
:class:`~shapiq.interaction_values.InteractionValues` and work with games from any source.
You can also call these plots directly on an explanation.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from shapiq import ExactComputer, region_attribution_plot


def game(coalitions: np.ndarray) -> np.ndarray:
    """Assign signed main effects and pairwise contributions to three players."""
    first, second, third = coalitions.astype(float).T
    return first - 2 * second + 0.5 * third + first * third - second * third


computer = ExactComputer(game, n_players=3)
region_tiles = np.array([[0, 0, 1], [0, 2, 1], [2, 2, 1]])
regions = np.repeat(np.repeat(region_tiles, 30, axis=0), 30, axis=1)

# %%
# Spatial contributions
# ---------------------
# The integers in the region map identify players, including for irregular
# regions. The grayscale image has the same pixel dimensions as the region
# map. Use ``overlay_alpha`` to set the opacity of the contributions over
# the image. Both views use the same signed color scale. The overlay helps
# locate contributions on the image. Use the opaque map to compare magnitudes by
# color, since the background affects the visible colors in the overlay.

coordinates = np.linspace(-1, 1, len(regions))
image = np.where(np.hypot(coordinates[:, None], coordinates[None, :]) < 0.75, 0.8, 0.3)
explanation = computer(index="SV", order=1)
figure, (map_ax, overlay_ax) = plt.subplots(1, 2, figsize=(7, 3.4), layout="constrained")
region_attribution_plot(explanation, regions, ax=map_ax, show_region_ids=True, colorbar=False)
explanation.plot_region_attribution(
    regions,
    show=False,
    ax=overlay_ax,
    image=image,
    show_region_ids=True,
    overlay_alpha=0.5,
    colorbar=False,
)
map_ax.set_title("Region contributions")
overlay_ax.set_title("Image overlay")
figure.colorbar(map_ax.images[0], ax=(map_ax, overlay_ax), label="Shapley contribution")
plt.show()

# %%
# Pairwise interactions
# ---------------------
# The matrix shows each pair in both directions. Gray marks the diagonal and
# any pair that is absent from the explanation.

interactions = computer(index="k-SII", order=2)
interactions.plot_interaction_heatmap(
    feature_names=["Region 0", "Region 1", "Region 2"],
    colorbar_label="Pairwise interaction (k-SII)",
)
