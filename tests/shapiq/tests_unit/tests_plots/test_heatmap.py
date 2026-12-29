"""Check spatial alignment, signed scores and missing entries in the two heatmaps."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.collections import LineCollection
from matplotlib.colors import to_rgba

import shapiq
from shapiq import ExactComputer, InteractionValues
from shapiq.plot import interaction_heatmap_plot, region_attribution_plot


@pytest.fixture
def scores():
    values: dict[tuple[int, ...], float] = {
        (0,): 0.4,
        (1,): -0.3,
        (2,): 0.0,
        (0, 1): -0.2,
        (1, 2): 0.0,
        (0, 1, 2): 0.9,
    }
    return InteractionValues(values, index="SII", n_players=3, min_order=1, max_order=3)


@pytest.fixture
def ax():
    figure, axes = plt.subplots()
    yield axes
    plt.close(figure)


@pytest.fixture
def axes():
    figure, pair = plt.subplots(ncols=2)
    yield pair
    plt.close(figure)


def test_region_values_and_boundaries_follow_irregular_segments(scores, ax):
    assert shapiq.region_attribution_plot is region_attribution_plot
    regions = np.array([[0, 0, 1], [0, 1, 1], [2, 2, 1]])
    assert region_attribution_plot(scores, regions, ax=ax, colorbar=False) is ax
    (image,) = ax.images
    np.testing.assert_array_equal(
        image.get_array(), [[0.4, 0.4, -0.3], [0.4, -0.3, -0.3], [0.0, 0.0, -0.3]]
    )
    assert image.get_interpolation() == "nearest"
    # Each straight section joins pixel edges only where adjacent labels change.
    (lines,) = ax.collections
    assert isinstance(lines, LineCollection)
    assert {tuple(map(tuple, segment)) for segment in lines.get_segments()} == {
        ((1.5, -0.5), (1.5, 0.5)),
        ((0.5, 0.5), (0.5, 1.5)),
        ((1.5, 1.5), (1.5, 2.5)),
        ((0.5, 0.5), (1.5, 0.5)),
        ((-0.5, 1.5), (1.5, 1.5)),
    }
    assert ax.figure.axes == [ax]


@pytest.mark.parametrize(
    ("channels", "dtype"),
    [(None, np.uint8), (None, np.bool_), (3, np.uint8), (4, np.float32), (4, np.float16)],
)
def test_overlay_preserves_image_alignment_and_opaque_colorbar(scores, ax, channels, dtype):
    regions = np.array([[0, 0, 1, 1], [0, 2, 2, 1]])
    gray = (regions == 1).astype(dtype)
    background = gray if channels is None else np.repeat(gray[..., None], channels, axis=-1)
    with plt.rc_context({"image.origin": "lower"}):
        assert region_attribution_plot(scores, regions, image=background, ax=ax) is ax
        photo, heatmap = sorted(ax.images, key=lambda image: image.get_zorder())
        np.testing.assert_array_equal(photo.get_array(), background)
        np.testing.assert_array_equal(
            heatmap.get_array(), [[0.4, 0.4, -0.3, -0.3], [0.4, 0.0, 0.0, -0.3]]
        )
        assert tuple(photo.get_extent()) == tuple(heatmap.get_extent()) == (-0.5, 3.5, 1.5, -0.5)
        assert photo.origin == heatmap.origin == "upper"
        assert photo.get_zorder() < heatmap.get_zorder()
        np.testing.assert_array_equal(heatmap.get_alpha(), np.full(regions.shape, 0.5))
        assert heatmap.colorbar.mappable is heatmap
        assert heatmap.colorbar.alpha is None
        assert not ax.texts
        ax.figure.canvas.draw()


def test_region_ids_stay_inside_nonconvex_regions_with_or_without_image(scores, axes):
    regions = np.array([[0, 1, 1, 0, 2], [0, 2, 1, 0, 2], [0, 0, 0, 0, 2]])
    regions = regions.repeat(9, axis=0).repeat(9, axis=1)
    plain, reference = axes
    region_attribution_plot(scores, regions, ax=plain, show_region_ids=True, colorbar=False)
    assert (
        scores.plot_region_attribution(
            regions,
            image=np.zeros_like(regions, dtype=np.uint8),
            ax=reference,
            show_region_ids=True,
            overlay_alpha=0,
            colorbar=False,
            show=False,
        )
        is reference
    )
    assert len(plain.images) == 1
    heatmap = max(reference.images, key=lambda image: image.get_zorder())
    np.testing.assert_array_equal(heatmap.get_alpha(), np.zeros(regions.shape))
    assert reference.collections
    for ax in axes:
        assert [label.get_text() for label in ax.texts] == ["0", "1", "2"]
        for label in ax.texts:
            col, row = map(int, label.get_position())
            area = regions[row - 3 : row + 4, col - 3 : col + 4]
            assert area.shape == (7, 7)
            np.testing.assert_array_equal(area, int(label.get_text()))
    assert [t.get_position() for t in plain.texts] == [t.get_position() for t in reference.texts]


@pytest.mark.parametrize("with_image", [True, False])
def test_missing_region_is_gray_and_measured_zero_is_white(ax, with_image):
    scores = InteractionValues.from_first_order_array(np.zeros(2), index="SV")
    del scores.dict_values[(0,)]
    regions = np.array([[0, 1]])
    image = np.zeros((1, 2, 3)) if with_image else None
    region_attribution_plot(scores, regions, image=image, ax=ax, overlay_alpha=0.25)
    heatmap = max(ax.images, key=lambda im: im.get_zorder())
    values = heatmap.get_array()
    np.testing.assert_array_equal(np.ma.getmaskarray(values), [[True, False]])
    assert values[0, 1] == 0
    np.testing.assert_allclose(heatmap.to_rgba(values)[0], [to_rgba("#ccc"), to_rgba("white")])
    if with_image:
        np.testing.assert_array_equal(heatmap.get_alpha(), [[1.0, 0.25]])


def test_interaction_heatmap_masks_diagonal_and_missing_pairs(scores, ax):
    assert shapiq.interaction_heatmap_plot is interaction_heatmap_plot
    names = ["a", "b", "c"]
    assert (
        scores.plot_interaction_heatmap(feature_names=names, ax=ax, colorbar=False, show=False)
        is ax
    )
    (image,) = ax.images
    values = image.get_array()
    np.testing.assert_array_equal(
        np.ma.getmaskarray(values), [[True, False, True], [False, True, False], [True, False, True]]
    )
    assert values[0, 1] == values[1, 0] == -0.2
    assert values[1, 2] == values[2, 1] == 0.0
    assert [t.get_text() for t in ax.get_xticklabels()] == names
    assert [t.get_text() for t in ax.get_yticklabels()] == names


def test_exact_pair_heatmap_distinguishes_stored_and_omitted_zeros(axes):
    def game(masks):
        a, b, c = masks.astype(float).T
        return (a - b) * (1 + c)

    exact = ExactComputer(game, n_players=3)
    for ax, index in zip(axes, ("SII", "k-SII"), strict=True):
        explanation = exact(index=index, order=2)
        interaction_heatmap_plot(explanation, ax=ax, colorbar=False)
        (heatmap,) = ax.images
        values = heatmap.get_array()
        assert values[0, 2] == 1 and values[1, 2] == -1
        # The exact k-SII aggregation omits this known zero. A plot cannot infer why.
        assert np.ma.is_masked(values[0, 1]) == ((0, 1) not in explanation.dict_values)
        if index == "SII":
            assert values[0, 1] == 0


@pytest.mark.parametrize("pairs", [{(0, 1): 0.7}, {(1, 0): 0.7}, {(0, 1): 0.7, (1, 0): 0.7}])
def test_heatmap_mirrors_both_pair_orientations(pairs, ax):
    scores = InteractionValues(pairs, index="SII", n_players=2, min_order=2, max_order=2)
    interaction_heatmap_plot(scores, ax=ax, colorbar=False)
    (heatmap,) = ax.images
    values = heatmap.get_array()
    np.testing.assert_array_equal(np.ma.getmaskarray(values), [[True, False], [False, True]])
    assert values[0, 1] == values[1, 0] == 0.7


def test_conflicting_pair_orientations_raise(scores):
    scores.dict_values[(1, 0)] = 0.0
    with pytest.raises(ValueError, match="Conflicting values for pair"):
        interaction_heatmap_plot(scores)


def test_shared_symmetric_scale_and_colorbar_label(scores, axes):
    region, matrix = axes
    region_attribution_plot(
        scores, np.array([[0, 1, 2]]), ax=region, max_score=0.5, colorbar_label="Score [unit]"
    )
    interaction_heatmap_plot(scores, ax=matrix, max_score=0.5, colorbar_label="Score [unit]")
    for ax in axes:
        (image,) = ax.images
        assert image.get_clim() == (-0.5, 0.5)
        np.testing.assert_allclose(
            image.to_rgba(np.array([-0.5, 0, 0.5])),
            [to_rgba("#1e88e5"), to_rgba("white"), to_rgba("#ff0d57")],
        )
        assert image.colorbar.ax.get_ylabel() == "Score [unit]"


def test_all_zero_interactions_have_a_neutral_colorbar(scores):
    scores.dict_values[(0, 1)] = 0.0
    ax = interaction_heatmap_plot(scores)
    assert ax is not None
    try:
        (image,) = ax.images
        np.testing.assert_allclose(
            image.to_rgba(np.array([-1.0, 0.0, 1.0])), [to_rgba("white")] * 3
        )
        assert image.colorbar is not None
        np.testing.assert_array_equal(image.colorbar.get_ticks(), [0.0])
    finally:
        plt.close()


@pytest.mark.parametrize("max_score", [0, -1, np.inf, np.nan, 0.1])
def test_color_limit_is_finite_positive_and_covers_values(scores, max_score):
    with pytest.raises(ValueError, match="max_score"):
        interaction_heatmap_plot(scores, max_score=max_score)


@pytest.mark.parametrize("overlay_alpha", [-0.1, 1.1, np.inf, np.nan])
def test_invalid_opacity_raises(scores, overlay_alpha):
    regions = np.array([[0, 1, 2]])
    with pytest.raises(ValueError, match="overlay_alpha"):
        region_attribution_plot(
            scores, regions, image=np.zeros_like(regions), overlay_alpha=overlay_alpha
        )


@pytest.mark.parametrize(
    "image",
    [np.zeros((2, 3)), np.zeros((1, 3, 2)), np.full((1, 3), np.nan), np.full((1, 3, 3), 1.5)],
)
def test_misaligned_or_invalid_pixels_raise(scores, image):
    with pytest.raises(ValueError, match="image"):
        region_attribution_plot(scores, np.array([[0, 1, 2]]), image=image)


@pytest.mark.parametrize(
    "regions", [np.array([0, 1, 2]), np.array([[0.0, 1.0, 2.0]]), np.array([[0, 2, 3]])]
)
def test_invalid_region_maps_raise(scores, regions):
    with pytest.raises(ValueError, match="regions"):
        region_attribution_plot(scores, regions)


def test_region_plot_does_not_reveal_values_under_a_mask(scores):
    regions = np.array([[0, 1, 2]])
    masked = np.ma.array(regions, mask=[[False, True, False]])
    with pytest.raises(ValueError, match="masked"):
        region_attribution_plot(scores, masked)
    with pytest.raises(ValueError, match="masked"):
        region_attribution_plot(scores, regions, image=masked)


def test_missing_order_and_bad_labels_raise(scores):
    with pytest.raises(ValueError, match="number of feature names"):
        interaction_heatmap_plot(scores, feature_names=["a", "b"])
    with pytest.raises(ValueError, match="No order-2"):
        interaction_heatmap_plot(scores.get_n_order(1))
    with pytest.raises(ValueError, match="No order-1"):
        region_attribution_plot(scores.get_n_order(2), np.array([[0, 1, 2]]))


@pytest.mark.parametrize("value", [np.nan, np.inf, 2j])
def test_invalid_scores_raise(scores, value):
    scores.dict_values[(0, 1)] = value
    with pytest.raises(ValueError, match="finite real"):
        interaction_heatmap_plot(scores)


@pytest.mark.parametrize("invalid", [True, np.bool_(1), 1.0, 0, -1, 3])
def test_invalid_pair_ids_cannot_be_used_as_array_indices(scores, invalid):
    scores.dict_values.clear()
    scores.dict_values[(0, invalid)] = 0.5
    with pytest.raises(ValueError, match="Invalid interaction"):
        interaction_heatmap_plot(scores)
    if invalid != 0:
        scores.dict_values[(invalid,)] = 0.75
        with pytest.raises(ValueError, match="Invalid interaction"):
            region_attribution_plot(scores, np.array([[0, 1, 2]]))


def test_show_delegates_to_pyplot(scores, axes, monkeypatch):
    called = []
    monkeypatch.setattr(plt, "show", lambda: called.append(True))
    region, matrix = axes
    assert scores.plot_region_attribution(np.array([[0, 1, 2]]), ax=region) is None
    assert scores.plot_interaction_heatmap(ax=matrix) is None
    assert called == [True, True]
