"""Offline checks for ViT features shared by full images and region coalitions."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import numpy as np
import pytest

from shapiq import get_explicit_subsets
from shapiq_games.vision import ViTRegionEncoder, image_outputs

if TYPE_CHECKING:
    from pathlib import Path

    from transformers import ViTImageProcessor, ViTModel


_IMAGE = np.random.default_rng(42).integers(0, 256, (21, 28, 3), dtype=np.uint8)


@pytest.fixture
def tiny_vit() -> tuple[ViTModel, ViTImageProcessor]:
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    config = transformers.ViTConfig(
        image_size=(24, 32),
        patch_size=(4, 8),
        hidden_size=12,
        num_hidden_layers=1,
        num_attention_heads=3,
        intermediate_size=24,
    )
    processor = transformers.ViTImageProcessor(size={"height": 24, "width": 32})
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(7)
        model = transformers.ViTModel(config, add_pooling_layer=False, use_mask_token=True)
    return model, processor


def test_frozen_whole_image_encoding_uses_the_native_cls_features(
    tiny_vit: tuple[ViTModel, ViTImageProcessor],
) -> None:
    torch = pytest.importorskip("torch")
    model, processor = tiny_vit
    model.double().train()
    encoder = ViTRegionEncoder(model, processor, batch_size=3)
    images = [_IMAGE, np.flip(_IMAGE, axis=1).copy(), _IMAGE[:3]]

    assert not model.training
    assert all(
        not parameter.requires_grad and parameter.dtype == torch.float32
        for parameter in model.parameters()
    )
    pixels = processor(images, input_data_format="channels_last", return_tensors="pt")
    with torch.inference_mode():
        expected = model(**pixels).last_hidden_state[:, 0].numpy()
    actual = encoder.encode_images(images)
    assert actual.dtype == np.float32
    np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(
        encoder.encode_images(images[1:]), expected[1:], rtol=1e-6, atol=1e-6
    )
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        np.testing.assert_array_equal(encoder.encode_images(images), actual)
    assert encoder.encode_images([]).shape == (0, expected.shape[1])


@pytest.mark.parametrize("mode", ["blur", "mask", "remove"])
def test_bound_coalitions_match_native_model_calls(
    tiny_vit: tuple[ViTModel, ViTImageProcessor], mode: Literal["blur", "mask", "remove"]
) -> None:
    torch = pytest.importorskip("torch")
    model, processor = tiny_vit
    with torch.no_grad():
        assert model.embeddings.mask_token is not None
        model.embeddings.mask_token.copy_(torch.linspace(-1, 1, model.config.hidden_size))
    encoder = ViTRegionEncoder(model, processor, batch_size=3)
    grid = (4, 3)
    if mode == "blur":
        bound = encoder.bind(_IMAGE, grid=grid, fill="blur")
    else:
        bound = encoder.bind(_IMAGE, grid=grid, mask_strategy=mode)

    # A 6x4 token grid split into 4x3 players, expanded to 24x32 canonical pixels.
    player_rows = np.repeat(np.arange(4), [8, 8, 4, 4])
    player_cols = np.repeat(np.arange(3), [16, 8, 8])
    np.testing.assert_array_equal(bound.regions, 3 * player_rows[:, None] + player_cols[None])
    assert bound.image.shape == (24, 32, 3)
    assert bound.image.dtype == np.uint8
    assert not bound.image.flags.writeable
    assert not bound.regions.flags.writeable
    assert bound.n_players == 12

    full = np.ones(bound.n_players, dtype=bool)
    partial = np.arange(bound.n_players) % 3 == 2
    coalitions = np.stack([np.zeros_like(full), partial, full])
    pixels = processor(
        bound.image, do_resize=False, input_data_format="channels_last", return_tensors="pt"
    )["pixel_values"]
    token_to_player = bound.regions[::4, ::8].ravel()
    with torch.inference_mode():
        if mode == "blur":
            from PIL import Image, ImageFilter

            blurred = np.asarray(Image.fromarray(bound.image).filter(ImageFilter.GaussianBlur(1)))
            images = np.where(coalitions[:, bound.regions, None], bound.image, blurred)
            inputs = processor(
                list(images),
                do_resize=False,
                input_data_format="channels_last",
                return_tensors="pt",
            )
            expected = model(**inputs).last_hidden_state[:, 0].numpy()
        elif mode == "mask":
            absent_patches = torch.from_numpy(~coalitions[:, token_to_player])
            learned = (
                model(pixels.repeat(len(coalitions), 1, 1, 1), bool_masked_pos=absent_patches)
                .last_hidden_state[:, 0]
                .numpy()
            )
            embedded = model.embeddings(pixels).repeat(len(coalitions), 1, 1)
            for row, absent in enumerate(absent_patches):
                embedded[row, 1:][absent] = model.embeddings.position_embeddings[0, 1:][absent]
            expected = model.layernorm(model.encoder(embedded).last_hidden_state)[:, 0].numpy()
            assert not np.allclose(expected[1], learned[1])
        else:
            embedded = model.embeddings(pixels)
            rows = []
            for coalition in coalitions:
                present = np.hstack([True, coalition[token_to_player]])
                encoded = model.encoder(embedded[:, present]).last_hidden_state
                rows.append(model.layernorm(encoded)[:, 0].numpy())
            expected = np.concatenate(rows)

    actual = bound(coalitions)
    assert actual.dtype == np.float32
    assert np.isfinite(actual).all()
    np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(actual[-1:], encoder.encode_images(_IMAGE[None]), atol=1e-6)
    np.testing.assert_allclose(bound(coalitions[::-1])[::-1], actual, atol=1e-6)
    np.testing.assert_allclose(bound(partial)[0], actual[1], atol=1e-6)
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        np.testing.assert_array_equal(bound(coalitions), actual)
    assert bound(np.empty((0, bound.n_players), dtype=bool)).shape == (0, actual.shape[1])


@pytest.mark.parametrize("mode", ["fill", "mask", "remove"])
@pytest.mark.parametrize("cache_size", [0, 16])
def test_image_game_encodes_only_unique_misses_in_bounded_batches(
    tiny_vit: tuple[ViTModel, ViTImageProcessor],
    mode: Literal["fill", "mask", "remove"],
    cache_size: int,
) -> None:
    model, processor = tiny_vit
    encoder = ViTRegionEncoder(model, processor, batch_size=3)
    if mode == "fill":
        replacement = np.full((24, 32, 3), 91, dtype=np.uint8)
        bound = encoder.bind(_IMAGE, grid=(2, 2), fill=replacement)
        replacement[:] = 0
        assert bound.fill is not None and not bound.fill.flags.writeable
    else:
        bound = encoder.bind(_IMAGE, grid=(2, 2), mask_strategy=mode)
    head_batches = []

    def head(features: np.ndarray) -> dict[str, np.ndarray]:
        head_batches.append(features.shape)
        return {"score": features[:, 0], "twice": 2 * features[:, 0]}

    games = image_outputs(bound, head, normalize=False, cache_size=cache_size)
    game = games.for_output("score")
    view = games.for_output("twice")
    assert view.mask_strategy == (None if mode == "fill" else mode)
    np.testing.assert_array_equal(view.image, bound.image)
    np.testing.assert_array_equal(view.regions, bound.regions)
    np.testing.assert_array_equal(view.masked_image([0, 0, 0, 0]), 91 if mode == "fill" else 128)

    pairs = get_explicit_subsets(4, [2])
    query = pairs[[5, 0, 1, 2, 5, 4, 3, 0]]
    expected = bound(query)[:, 0]
    head_batches.clear()
    encoder_batches = []

    def record_batch(_module, inputs) -> None:
        encoder_batches.append(tuple(inputs[0].shape[:2]))

    tokens = 13 if mode == "remove" else 25  # Two of four regions retain 12 of 24 patches.
    with model.encoder.register_forward_pre_hook(record_batch):
        np.testing.assert_array_equal(game(query), expected)
        assert encoder_batches == [(3, tokens)] * 2
        assert head_batches == [(6, model.config.hidden_size)]
        np.testing.assert_array_equal(view(query[::-1]), 2 * expected[::-1])
        assert len(encoder_batches) == (2 if cache_size else 4)
        games.clear_cache()
        encoder_batches.clear()
        np.testing.assert_array_equal(game(query[:3]), expected[:3])
        np.testing.assert_array_equal(game(query), expected)
        assert len(encoder_batches) == (2 if cache_size else 3)


def test_image_outputs_requires_a_bound_encoder_and_respects_its_intervention(
    tiny_vit: tuple[ViTModel, ViTImageProcessor],
) -> None:
    model, processor = tiny_vit
    encoder = ViTRegionEncoder(model, processor)
    bound = encoder.bind(_IMAGE)

    def evaluate(features: np.ndarray) -> dict[str, np.ndarray]:
        return {"score": features[:, 0]}

    with pytest.raises(TypeError, match=r"ViTRegionEncoder\.bind"):
        image_outputs(encoder, evaluate)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="evaluator"):
        image_outputs(bound, None)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="already define"):
        image_outputs(bound, evaluate, fill="mean")
    with pytest.raises(ValueError, match="already define"):
        image_outputs(bound, evaluate, regions=bound.regions)


def test_token_removal_batches_by_visible_patch_count_on_uneven_grids(
    tiny_vit: tuple[ViTModel, ViTImageProcessor],
) -> None:
    model, processor = tiny_vit
    encoder = ViTRegionEncoder(model, processor, batch_size=3)
    bound = encoder.bind(_IMAGE, grid=(4, 2), mask_strategy="remove")
    games = image_outputs(bound, lambda features: {"score": features[:, 0]}, normalize=False)
    game = games.for_output("score")
    # Each coalition shows one region, alternating between four and two native patches.
    masks = np.eye(8, dtype=bool)[[0, 4, 1, 5, 2, 6]]
    expected = bound(masks)[:, 0]
    sequence_lengths = []

    def record_length(_module, inputs) -> None:
        sequence_lengths.append(inputs[0].shape[1])

    with model.encoder.register_forward_pre_hook(record_length):
        np.testing.assert_array_equal(game(masks), expected)
    assert sorted(sequence_lengths) == [3, 5]


def test_large_queries_limit_temporary_feature_rows_before_head_evaluation(tiny_vit) -> None:
    model, processor = tiny_vit
    bound = ViTRegionEncoder(model, processor, batch_size=32).bind(_IMAGE, grid=(4, 3))
    batches = []

    def head(features: np.ndarray) -> dict[str, np.ndarray]:
        batches.append(len(features))
        return {"score": features[:, 0]}

    game = image_outputs(bound, head, normalize=False).for_output("score")
    batches.clear()
    masks = ((np.arange(1, 1031)[:, None] >> np.arange(12)) % 2).astype(bool)
    scores = game(masks)
    assert batches == [1024, 6]
    sample = [0, 1023, 1024, 1029]
    np.testing.assert_allclose(scores[sample], bound(masks[sample])[:, 0], rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("mode", ["remove", "mask", "blur"])
def test_patch_groups_match_the_same_coalitions_of_individual_patches(
    tiny_vit: tuple[ViTModel, ViTImageProcessor], mode: Literal["remove", "mask", "blur"]
) -> None:
    model, processor = tiny_vit
    encoder = ViTRegionEncoder(model, processor, batch_size=3)
    patch_regions = np.arange(24).reshape(6, 4) % 3
    if mode == "blur":
        grouped = encoder.bind(_IMAGE, patch_regions=patch_regions, fill="blur")
        native = encoder.bind(_IMAGE, grid=(6, 4), fill="blur")
    else:
        grouped = encoder.bind(_IMAGE, patch_regions=patch_regions, mask_strategy=mode)
        native = encoder.bind(_IMAGE, grid=(6, 4), mask_strategy=mode)
    assert grouped.n_players == 3
    masks = get_explicit_subsets(3, [0, 1, 2, 3])
    expected = native(masks[:, patch_regions.ravel()])
    expected_pixels = patch_regions.repeat(4, axis=0).repeat(8, axis=1)
    patch_regions.fill(0)
    np.testing.assert_array_equal(grouped.regions, expected_pixels)
    np.testing.assert_allclose(grouped(masks), expected, atol=1e-6, rtol=1e-6)


def test_each_patch_requires_exactly_one_valid_player_id(
    tiny_vit: tuple[ViTModel, ViTImageProcessor],
) -> None:
    model, processor = tiny_vit
    encoder = ViTRegionEncoder(model, processor)
    regions = np.arange(24).reshape(6, 4) % 3
    with pytest.raises(ValueError, match="not both"):
        encoder.bind(_IMAGE, grid=(3, 3), patch_regions=regions)
    for invalid in (
        regions.T,
        regions.astype(float),
        regions.astype(bool),
        regions - 1,
        regions * 2,
        np.ma.array(regions, mask=regions == 0),
    ):
        with pytest.raises(ValueError, match="regions"):
            encoder.bind(_IMAGE, patch_regions=invalid)


def test_direct_feature_calls_require_binary_masks(
    tiny_vit: tuple[ViTModel, ViTImageProcessor],
) -> None:
    model, processor = tiny_vit
    features = ViTRegionEncoder(model, processor).bind(_IMAGE, grid=(1, 2))
    for invalid in (np.nan, np.inf, -1, 2, 0.001, 1j, "1"):
        with pytest.raises(ValueError, match="binary"):
            features([invalid, 0])
    with pytest.raises(ValueError, match="binary"):
        features(np.ma.array([1, 0], mask=[True, False]))
    np.testing.assert_array_equal(features([1, 0]), features([True, False]))


def test_bind_validates_removal_grid_and_coalition_shape(
    tiny_vit: tuple[ViTModel, ViTImageProcessor],
) -> None:
    model, processor = tiny_vit
    with pytest.raises(ValueError, match="positive integer"):
        ViTRegionEncoder(model, processor, batch_size=0)
    encoder = ViTRegionEncoder(model, processor, batch_size=2)
    with pytest.raises(ValueError, match="not both"):
        encoder.bind(_IMAGE, mask_strategy="remove", fill="blur")
    for invalid_grid in (3, (7, 3), (0, 3), (False, 3), (3,), (3, 3, 2)):
        with pytest.raises(ValueError, match="grid"):
            encoder.bind(_IMAGE, grid=invalid_grid)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="four dimensions"):
        encoder.encode_images(_IMAGE)
    bound = encoder.bind(_IMAGE)
    for bad_masks in (True, np.ones(8, dtype=bool), np.ones((1, 9, 1), dtype=bool)):
        with pytest.raises(ValueError, match="9 columns"):
            bound(bad_masks)


def test_bind_requires_processor_pixels_to_match_the_model_patch_grid(tiny_vit) -> None:
    model, processor = tiny_vit
    wrong_size = type(processor)(size={"height": 25, "width": 32})
    with pytest.raises(ValueError, match="configured image size"):
        ViTRegionEncoder(model, wrong_size).bind(_IMAGE)


def test_loads_a_local_checkpoint_without_a_download(
    tiny_vit: tuple[ViTModel, ViTImageProcessor], tmp_path: Path
) -> None:
    model, processor = tiny_vit
    model.save_pretrained(tmp_path)
    processor.save_pretrained(tmp_path)
    original = ViTRegionEncoder(model, processor, batch_size=1)
    loaded = ViTRegionEncoder.from_pretrained(str(tmp_path), batch_size=1)
    np.testing.assert_array_equal(
        loaded.encode_images(_IMAGE[None]), original.encode_images(_IMAGE[None])
    )
