"""Check the emitted region and pairwise heatmaps against known interaction values."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.colors import to_rgba

from shapiq import InteractionValues, interaction_heatmap_plot, region_attribution_plot
from shapiq.plot import (
    interaction_heatmap_plot as plot_package_interaction_heatmap_plot,
    region_attribution_plot as plot_package_region_attribution_plot,
)


@pytest.fixture
def scores():
    return InteractionValues(
        {(0,): 0.4, (1,): -0.3, (2,): 0.0, (0, 1): -0.2, (1, 2): 0.0, (0, 1, 2): 0.9},
        index="SII",
        n_players=3,
        min_order=1,
        max_order=3,
    )


def test_region_plot_does_not_reveal_values_under_a_mask(scores):
    regions = np.array([[0, 1, 2]])
    masked = np.ma.array(regions, mask=[[False, True, False]])
    with pytest.raises(ValueError, match="masked"):
        region_attribution_plot(scores, masked)
    with pytest.raises(ValueError, match="masked"):
        region_attribution_plot(scores, regions, image=masked)


def test_region_values_and_boundaries_follow_irregular_segments(scores):
    assert region_attribution_plot is plot_package_region_attribution_plot
    regions = np.array([[0, 0, 1], [0, 1, 1], [2, 2, 1]])
    fig, ax = plt.subplots()
    try:
        assert region_attribution_plot(scores, regions, ax=ax, colorbar=False) is ax
        np.testing.assert_array_equal(
            ax.images[0].get_array(), [[0.4, 0.4, -0.3], [0.4, -0.3, -0.3], [0.0, 0.0, -0.3]]
        )
        assert ax.images[0].get_interpolation() == "nearest"
        # An L-shaped region has only local boundaries where pixel labels change.
        segments = {tuple(map(tuple, segment)) for segment in ax.collections[0].get_segments()}
        assert segments == {
            ((1.5, -0.5), (1.5, 0.5)),
            ((0.5, 0.5), (0.5, 1.5)),
            ((1.5, 1.5), (1.5, 2.5)),
            ((0.5, 0.5), (1.5, 0.5)),
            ((-0.5, 1.5), (0.5, 1.5)),
            ((0.5, 1.5), (1.5, 1.5)),
        }
        assert fig.axes == [ax]
    finally:
        plt.close(fig)


@pytest.mark.parametrize(
    ("channels", "pixel_dtype"), [(None, np.uint8), (None, np.bool_), (3, np.uint8), (4, np.uint8)]
)
def test_region_overlay_preserves_alignment_and_signed_colorbar(scores, channels, pixel_dtype):
    regions = np.array([[0, 0, 1, 1], [0, 2, 2, 1]])
    gray = np.arange(regions.size).astype(pixel_dtype).reshape(regions.shape)
    background = gray if channels is None else np.repeat(gray[..., None], channels, axis=-1)
    with plt.rc_context({"image.origin": "lower"}):
        fig, ax = plt.subplots()
        try:
            assert region_attribution_plot(scores, regions, image=background, ax=ax) is ax
            heatmap, photo = ax.images
            np.testing.assert_array_equal(
                heatmap.get_array(), [[0.4, 0.4, -0.3, -0.3], [0.4, 0.0, 0.0, -0.3]]
            )
            np.testing.assert_array_equal(photo.get_array(), background)
            assert (
                tuple(photo.get_extent())
                == tuple(heatmap.get_extent())
                == (
                    -0.5,
                    3.5,
                    1.5,
                    -0.5,
                )
            )
            assert photo.origin == heatmap.origin == "upper"
            assert photo.get_zorder() < heatmap.get_zorder()
            np.testing.assert_array_equal(heatmap.get_alpha(), np.full(regions.shape, 0.5))
            assert heatmap.colorbar is not None
            assert heatmap.colorbar.mappable is heatmap
            assert heatmap.colorbar.alpha is None
            assert not ax.texts
            fig.canvas.draw()
        finally:
            plt.close(fig)


def test_region_ids_are_independent_of_overlay_and_occupy_their_regions(scores):
    regions = np.array([[0, 1, 1, 0, 2], [0, 2, 1, 0, 2], [0, 0, 0, 0, 2]])
    background = np.zeros_like(regions, dtype=np.uint8)
    fig, (map_ax, reference_ax) = plt.subplots(ncols=2)
    try:
        region_attribution_plot(scores, regions, ax=map_ax, show_region_ids=True, colorbar=False)
        region_attribution_plot(
            scores,
            regions,
            image=background,
            ax=reference_ax,
            show_region_ids=True,
            overlay_alpha=0,
            colorbar=False,
        )
        assert len(map_ax.images) == 1
        np.testing.assert_array_equal(reference_ax.images[0].get_alpha(), np.zeros(regions.shape))
        assert reference_ax.collections
        for ax in (map_ax, reference_ax):
            assert [label.get_text() for label in ax.texts] == ["0", "1", "2"]
            for label in ax.texts:
                col, row = label.get_position()
                assert regions[int(row), int(col)] == int(label.get_text())
        assert [label.get_position() for label in map_ax.texts] == [
            label.get_position() for label in reference_ax.texts
        ]
        fig.canvas.draw()
    finally:
        plt.close(fig)


def test_nonconvex_region_labels_leave_a_margin_to_the_boundary(scores):
    regions = np.array([[0, 0, 0, 0], [0, 1, 1, 2], [0, 1, 2, 2]])
    regions = regions.repeat(9, axis=0).repeat(9, axis=1)
    fig, ax = plt.subplots()
    try:
        region_attribution_plot(scores, regions, ax=ax, show_region_ids=True, colorbar=False)
        for label in ax.texts:
            col, row = map(int, label.get_position())
            area = regions[row - 3 : row + 4, col - 3 : col + 4]
            assert area.shape == (7, 7)
            np.testing.assert_array_equal(area, int(label.get_text()))
    finally:
        plt.close(fig)


@pytest.mark.parametrize("overlay_alpha", [-0.1, 1.1, np.inf, np.nan])
def test_region_overlay_rejects_invalid_opacity(scores, overlay_alpha):
    regions = np.array([[0, 1, 2]])
    with pytest.raises(ValueError, match="overlay_alpha"):
        region_attribution_plot(
            scores, regions, image=np.zeros_like(regions), overlay_alpha=overlay_alpha
        )


@pytest.mark.parametrize(
    "image",
    [np.zeros((2, 3)), np.zeros((1, 3, 2)), np.full((1, 3), np.nan), np.full((1, 3, 3), 1.5)],
)
def test_region_overlay_rejects_misaligned_or_invalid_pixels(scores, image):
    with pytest.raises(ValueError, match="image"):
        region_attribution_plot(scores, np.array([[0, 1, 2]]), image=image)


def test_interaction_heatmap_distinguishes_zero_and_missing_pairs(scores):
    assert interaction_heatmap_plot is plot_package_interaction_heatmap_plot
    fig, ax = plt.subplots()
    try:
        interaction_heatmap_plot(scores, feature_names=["a", "b", "c"], ax=ax, colorbar=False)
        image = ax.images[0]
        values = image.get_array()
        np.testing.assert_array_equal(
            values.mask, [[True, False, True], [False, True, False], [True, False, True]]
        )
        assert values[0, 1] == values[1, 0] == -0.2
        assert values[1, 2] == values[2, 1] == 0.0
        assert image.cmap(image.norm(0.0)) == to_rgba("white")
        assert image.cmap.get_bad().tolist() != list(to_rgba("white"))
        assert [tick.get_text() for tick in ax.get_xticklabels()] == ["a", "b", "c"]
        assert [tick.get_text() for tick in ax.get_yticklabels()] == ["a", "b", "c"]
    finally:
        plt.close(fig)


@pytest.mark.parametrize("pair_values", [{(0, 1): 0.7}, {(1, 0): 0.7}, {(0, 1): 0.7, (1, 0): 0.7}])
def test_interaction_heatmap_mirrors_both_pair_orientations(pair_values):
    scores = InteractionValues(pair_values, index="SII", n_players=2, min_order=2, max_order=2)
    fig, ax = plt.subplots()
    try:
        interaction_heatmap_plot(scores, ax=ax, colorbar=False)
        values = ax.images[0].get_array()
        np.testing.assert_array_equal(values.mask, [[True, False], [False, True]])
        assert values[0, 1] == values[1, 0] == 0.7
    finally:
        plt.close(fig)


def test_interaction_heatmap_rejects_conflicting_pair_orientations():
    scores = InteractionValues(
        {(0, 1): 0.7, (1, 0): 0.0}, index="SII", n_players=2, min_order=2, max_order=2
    )
    with pytest.raises(ValueError, match="Conflicting values for pair"):
        interaction_heatmap_plot(scores)


def test_region_heatmap_distinguishes_zero_and_missing_attributions():
    sparse_scores = InteractionValues(
        {(1,): 0.0}, index="SV", n_players=2, min_order=1, max_order=1
    )
    fig, ax = plt.subplots()
    try:
        region_attribution_plot(sparse_scores, np.array([[0, 1]]), ax=ax, colorbar=False)
        values = ax.images[0].get_array()
        np.testing.assert_array_equal(values.mask, [[True, False]])
        assert values[0, 1] == 0
    finally:
        plt.close(fig)


def test_region_overlay_distinguishes_zero_and_missing_attributions():
    stored_scores: dict[tuple[int, ...], float | int] = {(1,): 0.0}
    sparse_scores = InteractionValues(
        stored_scores, index="SV", n_players=2, min_order=1, max_order=1
    )
    regions = np.array([[0, 1]])
    fig, ax = plt.subplots()
    try:
        region_attribution_plot(
            sparse_scores, regions, image=np.zeros((1, 2, 3)), ax=ax, overlay_alpha=0.25
        )
        heatmap = ax.images[0]
        np.testing.assert_array_equal(np.ma.getmaskarray(heatmap.get_array()), [[True, False]])
        np.testing.assert_array_equal(heatmap.get_alpha(), [[1.0, 0.25]])
        np.testing.assert_allclose(heatmap.cmap(heatmap.norm(np.array([0.0])))[0], to_rgba("white"))
        np.testing.assert_allclose(heatmap.cmap.get_bad(), to_rgba("#cccccc"))
    finally:
        plt.close(fig)


def test_manually_shared_symmetric_scale_and_colorbar_label(scores):
    fig, (region_ax, matrix_ax) = plt.subplots(1, 2)
    try:
        kwargs = {"max_score": 0.5, "colorbar_label": "Score [unit]"}
        region_attribution_plot(scores, np.array([[0, 1, 2]]), ax=region_ax, **kwargs)
        interaction_heatmap_plot(scores, ax=matrix_ax, **kwargs)
        for ax in (region_ax, matrix_ax):
            image = ax.images[0]
            assert image.get_clim() == (-0.5, 0.5)
            np.testing.assert_allclose(image.cmap(image.norm(-0.5)), to_rgba("#1e88e5"))
            np.testing.assert_allclose(image.cmap(image.norm(0.5)), to_rgba("#ff0d57"))
        assert [ax.get_ylabel() for ax in fig.axes[2:]] == ["Score [unit]", "Score [unit]"]
    finally:
        plt.close(fig)


@pytest.mark.parametrize("max_score", [0, -1, np.inf, np.nan, 0.1])
def test_color_limit_must_be_finite_positive_and_cover_display_values(scores, max_score):
    with pytest.raises(ValueError, match="max_score"):
        interaction_heatmap_plot(scores, max_score=max_score)


@pytest.mark.parametrize(
    "regions", [np.array([0, 1, 2]), np.array([[0.0, 1.0, 2.0]]), np.array([[0, 2, 3]])]
)
def test_invalid_region_maps_raise(scores, regions):
    with pytest.raises(ValueError, match="regions"):
        region_attribution_plot(scores, regions)


def test_missing_order_and_bad_feature_labels_are_reported(scores):
    with pytest.raises(ValueError, match="number of feature names"):
        interaction_heatmap_plot(scores, feature_names=["a", "b"])
    with pytest.raises(ValueError, match="No order-2"):
        interaction_heatmap_plot(scores.get_n_order(1))
    with pytest.raises(ValueError, match="No order-1"):
        region_attribution_plot(scores.get_n_order(2), np.array([[0, 1, 2]]))


def test_nonfinite_recorded_values_raise():
    scores = InteractionValues({(0, 1): np.nan}, index="SII", n_players=2, min_order=2, max_order=2)
    with pytest.raises(ValueError, match="values to plot must be finite"):
        interaction_heatmap_plot(scores)


@pytest.mark.parametrize("invalid", [True, np.bool_(1), 1.0])
def test_invalid_player_ids_cannot_be_used_as_array_indices(invalid):
    scores = InteractionValues(
        {(invalid,): 0.75, (0, invalid): 0.5}, index="k-SII", n_players=2, min_order=1, max_order=2
    )
    with pytest.raises(ValueError, match="Invalid interaction"):
        region_attribution_plot(scores, np.array([[0, 1]]))
    with pytest.raises(ValueError, match="Invalid interaction"):
        interaction_heatmap_plot(scores)


def test_all_zero_interactions_have_neutral_fill(scores):
    zero_scores = InteractionValues(
        {(1, 2): 0.0}, index="SII", n_players=scores.n_players, min_order=2, max_order=2
    )
    fig, ax = plt.subplots()
    try:
        interaction_heatmap_plot(zero_scores, ax=ax)
        image = ax.images[0]
        assert image.cmap(image.norm(0.0)) == to_rgba("white")
        np.testing.assert_array_equal(fig.axes[1].get_yticks(), [0.0])
    finally:
        plt.close(fig)


def test_explanation_methods_draw_on_supplied_axes(scores):
    fig, (map_ax, matrix_ax) = plt.subplots(ncols=2)
    try:
        regions = np.array([[0, 1, 2]])
        assert (
            scores.plot_region_attribution(
                regions, ax=map_ax, show_region_ids=True, show=False, colorbar=False
            )
            is map_ax
        )
        assert (
            scores.plot_interaction_heatmap(
                ax=matrix_ax, feature_names=["a", "b", "c"], show=False, colorbar=False
            )
            is matrix_ax
        )
        assert [label.get_text() for label in map_ax.texts] == ["0", "1", "2"]
        assert [tick.get_text() for tick in matrix_ax.get_xticklabels()] == ["a", "b", "c"]
        assert fig.axes == [map_ax, matrix_ax]
    finally:
        plt.close(fig)


def test_show_delegates_to_pyplot(scores, monkeypatch):
    called = []
    monkeypatch.setattr(plt, "show", lambda: called.append(True))
    fig, ax = plt.subplots()
    try:
        assert interaction_heatmap_plot(scores, ax=ax, colorbar=False, show=True) is None
        assert scores.plot_region_attribution(np.array([[0, 1, 2]]), ax=ax) is None
        assert scores.plot_interaction_heatmap(ax=ax) is None
        assert called == [True, True, True]
    finally:
        plt.close(fig)
