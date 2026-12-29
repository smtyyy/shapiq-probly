"""Signed spatial attribution and pairwise interaction heatmaps."""

from __future__ import annotations

from math import isfinite
from numbers import Real
from typing import TYPE_CHECKING, cast

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap

from shapiq._members import valid_players

from ._config import BLUE, LINES, NEUTRAL, RED

if TYPE_CHECKING:
    from collections.abc import Sequence

    from matplotlib.axes import Axes
    from matplotlib.figure import Figure
    from matplotlib.image import AxesImage

    from shapiq.interaction_values import InteractionValues

__all__ = ["interaction_heatmap_plot", "region_attribution_plot"]


def _order_values(interaction_values: InteractionValues, order: int) -> np.ma.MaskedArray:
    """Keep recorded zeros distinct from the omissions filled by get_n_order_values."""
    n_players = interaction_values.n_players
    values = np.full((n_players,) * order, np.nan)
    for interaction, value in interaction_values.dict_values.items():
        if isinstance(interaction, tuple) and len(interaction) != order:
            continue
        if not valid_players(interaction, n_players):
            msg = f"Invalid interaction {interaction} for {n_players} players."
            raise ValueError(msg)
        if not isinstance(value, Real) or not isfinite(value):
            msg = "The interaction values to plot must be finite real numbers."
            raise ValueError(msg)
        if order == 2:
            if not np.isnan(values[interaction]) and values[interaction] != value:
                msg = f"Conflicting values for pair {tuple(sorted(interaction))}."
                raise ValueError(msg)
            values[interaction[::-1]] = value
        values[interaction] = value
    if np.isnan(values).all():
        msg = f"No order-{order} interaction values available to plot."
        raise ValueError(msg)
    return np.ma.masked_invalid(values, copy=False)


def _plot_signed_heatmap(
    values: np.ma.MaskedArray,
    *,
    ax: Axes | None,
    max_score: float | None,
    colorbar: bool,
    colorbar_label: str,
    regions: np.ndarray | None = None,
) -> tuple[Axes, AxesImage]:
    """Draw values with a symmetric scale and a distinct shade for unavailable values."""
    max_abs = float(np.abs(values).max())
    if max_score is not None and (not isfinite(max_score) or max_score <= 0):
        msg = "max_score must be finite and strictly positive."
        raise ValueError(msg)
    if max_score is not None and max_score < max_abs:
        msg = "max_score must be at least the largest absolute value to display."
        raise ValueError(msg)
    limit = max_score if max_score is not None else (max_abs or 1.0)
    all_zero = max_score is None and max_abs == 0
    colors = [NEUTRAL.hex] * 3 if all_zero else [BLUE.hex, NEUTRAL.hex, RED.hex]
    # An odd number of colors puts a stored zero exactly at white.
    cmap = LinearSegmentedColormap.from_list("shapiq_signed", colors, N=257).with_extremes(
        bad=LINES.hex
    )
    if ax is None:
        _, ax = plt.subplots(layout="constrained")
    heatmap = ax.imshow(
        values if regions is None else values[regions],
        vmin=-limit,
        vmax=limit,
        cmap=cmap,
        interpolation="nearest",
        origin="upper",
        aspect="equal",
    )
    if colorbar:
        fig = cast("Figure", ax.get_figure())
        ticks = [0.0] if all_zero else None
        fig.colorbar(heatmap, ax=ax, label=colorbar_label, ticks=ticks)
    return ax, heatmap


def _region_boundaries(regions: np.ndarray) -> LineCollection:
    """Draw each straight boundary once, even on large regular grids."""

    def horizontal(labels: np.ndarray) -> np.ndarray:
        # A run of adjacent edges has two endpoints on half-pixel coordinates.
        edges = labels[:-1] != labels[1:]
        endpoints = np.diff(edges, axis=1, prepend=False, append=False)
        row, col = np.nonzero(endpoints)
        return np.column_stack((col - 0.5, row + 0.5)).reshape(-1, 2, 2)

    segments = [*horizontal(regions), *horizontal(regions.T)[:, :, ::-1]]
    return LineCollection(segments, colors=LINES.hex, linewidths=0.6)


def _validate_region_image(image: np.ndarray, regions: np.ndarray) -> None:
    """Require valid display pixels aligned to the region map."""
    valid_channels = image.ndim == 2 or (image.ndim == 3 and image.shape[2] in (3, 4))
    if not valid_channels or image.shape[:2] != regions.shape:
        msg = (
            "image must have the same height and width as regions, with gray, RGB, or RGBA pixels."
        )
        raise ValueError(msg)

    integer_pixels = np.issubdtype(image.dtype, np.integer)
    binary_grayscale = image.ndim == 2 and np.issubdtype(image.dtype, np.bool_)
    if (
        not (binary_grayscale or integer_pixels or np.issubdtype(image.dtype, np.floating))
        or not np.isfinite(image).all()
    ):
        msg = "image must contain finite real pixel values."
        raise ValueError(msg)
    if image.ndim == 3 and (image.min() < 0 or image.max() > (255 if integer_pixels else 1)):
        msg = "RGB and RGBA image values must be in [0, 255] for integers or [0, 1] for floats."
        raise ValueError(msg)


def _draw_region_ids(ax: Axes, regions: np.ndarray) -> None:
    """Keep labels clear of boundaries, breaking ties by proximity to the centroid."""
    from matplotlib.patheffects import withStroke
    from scipy.ndimage import distance_transform_edt, find_objects

    outline = withStroke(linewidth=2, foreground="black")
    # find_objects reserves zero for the background. Every region is present by validation.
    for region_id, bounds in enumerate(find_objects(regions.astype(int) + 1)):
        mask = regions[bounds] == region_id
        clearance = distance_transform_edt(np.pad(mask, 1))[1:-1, 1:-1]
        candidates = np.argwhere(clearance == clearance.max())
        center = np.argwhere(mask).mean(axis=0)
        row, col = candidates[np.square(candidates - center).sum(axis=1).argmin()]
        ax.text(
            col + bounds[1].start,
            row + bounds[0].start,
            str(region_id),
            ha="center",
            va="center",
            color=NEUTRAL.hex,
            fontsize="small",
            path_effects=[outline],
        )


def region_attribution_plot(
    interaction_values: InteractionValues,
    regions: np.ndarray,
    *,
    image: np.ndarray | None = None,
    show_region_ids: bool = False,
    overlay_alpha: float = 0.5,
    ax: Axes | None = None,
    max_score: float | None = None,
    colorbar: bool = True,
    colorbar_label: str | None = None,
    show: bool = False,
) -> Axes | None:
    """Draw first-order attributions in the spatial layout of a region map.

    Every pixel has the value of its region. Positive contributions are red, negative
    contributions are blue, and explicit zeros are white. Regions with no recorded first-order
    value are gray. Use an opaque map for comparing magnitudes. A background image
    changes the visible colors of the overlay.

    Args:
        interaction_values: An explanation with at least one first-order contribution.
        regions: A nonempty 2D integer array using all region IDs from zero to
            ``interaction_values.n_players - 1``. Regions may have irregular shapes.
        image: Optional pixel-aligned background with the same height and width as
            ``regions``. Accepts finite grayscale, RGB, or RGBA arrays. Grayscale
            can also be boolean. RGB and RGBA values range from 0 to 255 for
            integers and from 0 to 1 for floats.
        show_region_ids: Whether to label each region with its zero-based ID.
        overlay_alpha: Opacity from 0 to 1 of the contributions over ``image``.
            Unrecorded values stay gray when the overlay is visible. Use 0 and
            ``colorbar=False`` to show the image and region boundaries alone.
        ax: Axes to draw on. If omitted, create an axes in a new figure.
        max_score: Positive symmetric color limit, at least as large as every absolute value
            displayed. If omitted, scale to the largest absolute value. Use the same limit
            across plots to compare colors directly.
        colorbar: Whether to add a colorbar.
        colorbar_label: Custom label for the colorbar, such as a name and unit.
        show: Whether to call ``plt.show()`` instead of returning the axes.

    Returns:
        The plot axes if ``show=False``, otherwise ``None``.

    Raises:
        ValueError: If the regions do not match the explanation, first-order values are absent
            or nonfinite, or the image, opacity, or color limit is invalid.

    Examples:
        >>> from shapiq import InteractionValues
        >>> scores = InteractionValues(
        ...     {(0,): 0.3, (1,): -0.2}, index="SV", n_players=2, min_order=1, max_order=1
        ... )
        >>> ax = region_attribution_plot(scores, np.array([[0, 0], [0, 1]]))
    """
    if np.ma.is_masked(regions) or np.ma.is_masked(image):
        msg = "The region map and background image must not contain masked entries."
        raise ValueError(msg)
    regions = np.asarray(regions)
    if (
        regions.ndim != 2
        or regions.size == 0
        or not np.issubdtype(regions.dtype, np.integer)
        or not np.array_equal(np.unique(regions), np.arange(interaction_values.n_players))
    ):
        msg = "regions must be a nonempty 2D integer array with one label for every player."
        raise ValueError(msg)
    if not 0 <= overlay_alpha <= 1:
        msg = "overlay_alpha must be between 0 and 1."
        raise ValueError(msg)
    if image is not None:
        image = np.asarray(image)
        _validate_region_image(image, regions)
        # Matplotlib cannot resample an RGBA image at half precision.
        if image.dtype == np.float16:
            image = image.astype(np.float32)

    values = _order_values(interaction_values, order=1)
    ax, heatmap = _plot_signed_heatmap(
        values,
        ax=ax,
        max_score=max_score,
        colorbar=colorbar,
        colorbar_label="Region contribution" if colorbar_label is None else colorbar_label,
        regions=regions,
    )
    if image is not None:
        ax.imshow(
            image,
            cmap="gray",
            interpolation="nearest",
            origin="upper",
            extent=heatmap.get_extent(),
            aspect="equal",
            zorder=heatmap.get_zorder() - 1,
        )
        missing = np.ma.getmaskarray(values)[regions]
        opacity = np.where(missing & (overlay_alpha > 0), 1.0, float(overlay_alpha))
        heatmap.set_alpha(opacity)
    ax.add_collection(_region_boundaries(regions), autolim=False)
    if show_region_ids:
        _draw_region_ids(ax, regions)
    ax.tick_params(left=False, bottom=False, labelleft=False, labelbottom=False)
    ax.spines[:].set_color(LINES.hex)
    if show:
        plt.show()
        return None
    return ax


def interaction_heatmap_plot(
    interaction_values: InteractionValues,
    *,
    feature_names: Sequence[str] | None = None,
    ax: Axes | None = None,
    max_score: float | None = None,
    colorbar: bool = True,
    colorbar_label: str | None = None,
    show: bool = False,
) -> Axes | None:
    """Draw pairwise interaction values for one explanation as a symmetric matrix.

    Each cell shows the stored interaction of its row and column features. The diagonal and
    unrecorded pairs are gray, while an explicitly stored zero is white. Blues and reds encode
    negative and positive interactions. Either orientation of a pair can be stored. When both
    orientations are present, their values must agree.

    Args:
        interaction_values: An explanation with at least one pairwise interaction.
        feature_names: Optional labels in player order. Defaults to the player indices.
        ax: Axes to draw on. If omitted, create an axes in a new figure.
        max_score: Positive symmetric color limit, at least as large as every absolute value
            displayed. If omitted, scale to the largest absolute value. Use the same limit
            across plots to compare colors directly.
        colorbar: Whether to add a colorbar.
        colorbar_label: Custom label for the colorbar, such as a name and unit.
        show: Whether to call ``plt.show()`` instead of returning the axes.

    Returns:
        The plot axes if ``show=False``, otherwise ``None``.

    Raises:
        ValueError: If the feature names do not match the number of players, pairwise values
            are absent, nonfinite, or conflicting, or the supplied color limit is invalid.

    Examples:
        >>> from shapiq import InteractionValues
        >>> scores = InteractionValues(
        ...     {(0, 1): 0.3}, index="k-SII", n_players=2, min_order=2, max_order=2
        ... )
        >>> ax = interaction_heatmap_plot(scores, feature_names=["Feature A", "Feature B"])
    """
    n_players = interaction_values.n_players
    names = [str(i) for i in range(n_players)] if feature_names is None else list(feature_names)
    if isinstance(feature_names, str) or len(names) != n_players:
        msg = "The number of feature names must match the number of players."
        raise ValueError(msg)
    ax, _ = _plot_signed_heatmap(
        _order_values(interaction_values, order=2),
        ax=ax,
        max_score=max_score,
        colorbar=colorbar,
        colorbar_label="Pairwise interaction" if colorbar_label is None else colorbar_label,
    )
    ax.set_xticks(range(n_players), names)
    ax.set_yticks(range(n_players), names)
    if feature_names is not None:
        plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    if show:
        plt.show()
        return None
    return ax
