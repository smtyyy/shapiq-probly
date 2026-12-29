"""RGB image views share the same intervention and only evaluate missing coalitions."""

from __future__ import annotations

import pickle

import numpy as np
import pytest

from shapiq import ExactComputer
from shapiq_games.outputs import GameOutputs
from shapiq_games.vision import grid_regions, image_outputs
from shapiq_games.vision._region_game import RegionGame


def _brightness(images: np.ndarray) -> dict[str, np.ndarray]:
    light = images.mean(axis=(1, 2, 3)) / 255
    return {"light": light, "dark": 1 - light}


def test_two_pixels_agree_with_direct_masks_and_exact_contributions():
    masks = np.array([[0, 0], [1, 0], [0, 1], [1, 1]], dtype=bool)
    white = np.full((1, 2, 3), 255, dtype=np.uint8)
    games = image_outputs(
        white, _brightness, regions=np.array([[0, 1]]), fill="black", normalize=False
    )
    direct = GameOutputs(2, lambda rows: {"light": rows.mean(axis=1)})
    light = games.for_output("light")
    assert isinstance(light, RegionGame)
    expected = [0, 0.5, 0.5, 1]
    np.testing.assert_array_equal(light(masks), expected)
    np.testing.assert_array_equal(direct.for_output("light")(masks), expected)
    np.testing.assert_array_equal(games.for_output("dark")(masks), [1, 0.5, 0.5, 0])
    exact = ExactComputer(light)(index="SV", order=1)
    np.testing.assert_allclose(exact.get_n_order_values(1), [0.5, 0.5], rtol=0, atol=1e-12)
    np.testing.assert_allclose(light.attribution_map(exact), [[0.5, 0.5]], rtol=0, atol=1e-12)
    assert [patch.size for patch in light.player_images()] == [(1, 1), (1, 1)]


@pytest.mark.parametrize("fill", ["black", None])
def test_masked_pixels_are_the_evaluator_inputs_and_shared_across_views(fill):
    image = np.arange(18, dtype=np.uint8).reshape(2, 3, 3) * 10
    regions = np.array([[0, 0, 1], [0, 2, 2]])
    calls = []

    def evaluate(images):
        calls.append(images.copy())
        return _brightness(images)

    source = image_outputs(image, evaluate, regions=regions, fill=fill)
    light = source.for_output("light")
    dark = source.for_output("dark")
    assert light.mask_strategy is None
    color = np.zeros(3) if fill == "black" else image.reshape(-1, 3).mean(0).round()
    baseline = np.broadcast_to(color.astype(np.uint8), image.shape)
    np.testing.assert_array_equal(np.concatenate(calls), [baseline, image])
    assert light.empty_value == pytest.approx(color.mean() / 255, abs=1e-12)
    assert dark.original_model_output == pytest.approx(1 - image.mean() / 255, abs=1e-12)
    calls.clear()

    masks = np.array([[1, 0, 1], [1, 1, 0], [1, 0, 1]], dtype=bool)
    expected = np.where(masks[:, regions, None], image, baseline)
    scores = (expected.mean(axis=(1, 2, 3)) - color.mean()) / 255
    np.testing.assert_allclose(light(masks), scores, rtol=0, atol=1e-12)
    np.testing.assert_allclose(dark(masks[::-1]), -scores[::-1], rtol=0, atol=1e-12)
    np.testing.assert_array_equal(light.masked_image(masks[0]), expected[0])
    np.testing.assert_array_equal(dark.masked_image(masks[1]), expected[1])
    assert len(calls) == 1
    np.testing.assert_array_equal(calls[0], expected[:2])

    source.clear_cache()
    assert light(())[0] == 0  # RegionGame retains the empty value.
    assert len(calls) == 1
    dark(masks[0])
    assert len(calls) == 2


def test_source_owns_snapshots_of_pixels_regions_and_replacement():
    image = np.arange(12, dtype=np.uint8).reshape(2, 2, 3)
    regions = np.array([[0, 0], [1, 2]])
    fill = np.full_like(image, 128)
    expected = image.copy()
    expected[1, 0] = 128
    source = image_outputs(image, _brightness, regions=regions, fill=fill, normalize=False)
    image[:] = 255
    regions[:] = 0
    fill[:] = 0

    game = source.for_output("light")
    assert not game.image.flags.writeable
    assert not game.regions.flags.writeable
    np.testing.assert_array_equal(game.masked_image([1, 0, 1]), expected)
    assert game((0, 2))[0] == pytest.approx(expected.mean() / 255, abs=1e-12)
    restored = pickle.loads(pickle.dumps(game, protocol=4))
    assert not restored.image.flags.writeable
    assert not restored.regions.flags.writeable
    np.testing.assert_array_equal(restored((0, 2)), game((0, 2)))
    with pytest.raises(ValueError, match="3 columns"):
        game.value_function(np.zeros((1, 2), dtype=bool))
    with pytest.raises(ValueError, match="binary"):
        game.value_function(np.array([1, -1, 0]))


def test_late_chunk_failure_cannot_cache_any_scores_for_the_request():
    calls = []

    def evaluate(images):
        calls.append(len(images))
        outputs = _brightness(images)
        if fail and len(calls) == 2:
            outputs["dark"][-1] = np.nan
        return outputs

    fail = False
    source = image_outputs(
        np.ones((1, 6, 3)), evaluate, regions=grid_regions(1, 6, 1, 6), fill="black"
    )
    light = source.for_output("light")
    dark = source.for_output("dark")
    masks = ((np.arange(1, 35)[:, None] >> np.arange(6)) % 2).astype(bool)
    calls.clear()
    fail = True
    with pytest.raises(ValueError, match="finite"):
        light(masks)
    assert calls == [16, 16]
    fail = False
    calls.clear()
    np.testing.assert_allclose(dark(masks), -masks.mean(1), rtol=0, atol=1e-12)
    np.testing.assert_allclose(light(masks), masks.mean(1), rtol=0, atol=1e-12)
    assert calls == [16, 16, 2]


@pytest.mark.parametrize(
    "regions",
    [
        None,
        np.zeros((1, 2), dtype=int),
        np.array([[0, 2], [0, 2]]),
        np.ma.array([[0, 0], [1, 1]], mask=[[True, False], [False, False]]),
    ],
)
def test_invalid_regions_fail_before_model_evaluation(regions):
    with pytest.raises(ValueError, match="regions"):
        image_outputs(
            np.zeros((2, 2, 3)), lambda _: pytest.fail("unexpected evaluation"), regions=regions
        )


def test_empty_rgb_image_and_mismatched_fill_are_rejected():
    with pytest.raises(ValueError, match="nonempty"):
        image_outputs(np.empty((0, 2, 3)), _brightness, regions=np.empty((0, 2)))
    with pytest.raises(ValueError, match="shape"):
        image_outputs(
            np.ones((1, 2, 3)), _brightness, regions=np.array([[0, 1]]), fill=np.zeros((1, 1, 3))
        )
