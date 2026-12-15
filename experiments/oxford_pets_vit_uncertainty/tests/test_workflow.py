"""Exercise the ViT/head/game/benchmark composition offline with a tiny real Transformer."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import torch
from experiments._shared.runtime import RuntimeInfo
from experiments.oxford_pets_vit_uncertainty.helpers import (
    MODES,
    Config,
    bind_mode,
    coalition_table,
    explain_table,
    fit_heads,
    mean_probabilities,
    quality_coalitions,
)
from experiments.oxford_pets_vit_uncertainty.reporting import plot_approximation
from transformers import ViTConfig, ViTImageProcessor, ViTModel

from shapiq import InteractionValues
from shapiq_games.vision import ViTRegionEncoder

if TYPE_CHECKING:
    from pathlib import Path

    from experiments._shared.oxford import PreparedData


def test_exact_workflow_uses_real_tiny_vit_and_cached_trained_heads(tmp_path: Path) -> None:
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(4)
        backbone = ViTModel(
            ViTConfig(
                image_size=32,
                patch_size=8,
                hidden_size=16,
                num_hidden_layers=1,
                num_attention_heads=2,
                intermediate_size=24,
            ),
            add_pooling_layer=False,
        )
    encoder = ViTRegionEncoder(
        backbone, ViTImageProcessor(size={"height": 32, "width": 32}), batch_size=2
    )
    config = Config(
        grid=(2, 2),
        budgets=(16,),
        benchmark_seeds=(0,),
        max_epochs=2,
        patience=1,
        n_images=1,
        quality_images=1,
        feature_device="cpu",
        feature_batch_size=2,
    )
    images = np.random.default_rng(7).integers(0, 256, (15, 32, 32, 3), dtype=np.uint8)
    features = torch.from_numpy(encoder.encode_images(images))
    labels = torch.arange(15) % 3
    data: PreparedData = {
        "datasets": {},
        "identities": {"trainval": [f"image_{i}" for i in range(15)], "test": ["test_image"]},
        "labels": {"trainval": labels, "test": labels[:1]},
        "classes": ["first", "second", "third"],
        "train": torch.arange(12),
        "validation": torch.arange(12, 15),
    }
    heads = fit_heads(tmp_path, data, features, config)
    cached_heads = fit_heads(tmp_path, data, features, replace(config, n_images=2))
    np.testing.assert_equal(cached_heads.loaded_from_cache, desired=True)
    np.testing.assert_equal(cached_heads.fingerprint, heads.fingerprint)
    probabilities = mean_probabilities(heads, features[:1])
    target = int(probabilities[0].argmax())
    runtime = RuntimeInfo(
        requested_device="cpu",
        device="cpu",
        available_backends={"cpu": True},
        platform="offline test",
        thread_count=torch.get_num_threads(),
        feature_batch_size=2,
        encoder_dtype="float32",
        training_device="cpu",
        training_dtype="float32",
        head_inference_device="cpu",
        head_inference_dtype="float64",
        fallback_reason=None,
    )
    grand = []
    for mode in MODES:
        bound = bind_mode(encoder, images[0], mode, config.grid)
        table = coalition_table(tmp_path, bound, "test_image", mode, config, runtime)
        cached = coalition_table(tmp_path, bound, "test_image", mode, config, runtime)
        np.testing.assert_equal(cached.loaded_from_cache, desired=True)
        torch.testing.assert_close(cached.features, table.features)
        torch.testing.assert_close(table.features[-1], features[0], rtol=2e-5, atol=2e-5)
        explanation = explain_table("test_image", mode, target, 0, bound, table, heads, 0)
        grand.append([scores[-1] for scores in explanation.scores.values()])
        np.testing.assert_allclose(explanation.scores["P"][-1], probabilities[0, target], atol=1e-6)
        path = tmp_path / f"{mode}_eu.json"
        explanation.exact["EU"]["k-SII"].to_json_file(path)
        loaded = InteractionValues.from_json_file(path)
        np.testing.assert_equal(loaded.dict_values, explanation.exact["EU"]["k-SII"].dict_values)
    np.testing.assert_allclose(grand, np.tile(grand[0], (3, 1)), atol=1e-6)


def test_quality_masks_are_paired_unique_and_include_both_endpoints() -> None:
    masks = quality_coalitions(Config())
    np.testing.assert_equal(masks.shape[1], 9)
    np.testing.assert_equal(len(np.unique(masks, axis=0)), len(masks))
    np.testing.assert_equal(masks.sum(axis=1).min(), 0)
    np.testing.assert_equal(masks.sum(axis=1).max(), 9)
    np.testing.assert_equal((masks.sum(axis=1) == 0).sum(), 1)
    np.testing.assert_equal((masks.sum(axis=1) == 9).sum(), 1)


@pytest.mark.parametrize("grid,budgets", [((1, 1), (2,)), ((4, 3), (64,)), ((2, 2), (32,))])
def test_exact_experiment_rejects_unsupported_size(
    grid: tuple[int, int], budgets: tuple[int, ...]
) -> None:
    with pytest.raises(ValueError):
        Config(grid=grid, budgets=budgets)


def test_auto_device_fallback_is_verified_and_other_failures_propagate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from experiments.oxford_pets_vit_uncertainty import helpers

    monkeypatch.setattr(helpers, "select_feature_device", lambda requested: "mps")
    monkeypatch.setattr(helpers, "available_feature_backends", lambda: {"mps": True, "cpu": True})
    attempts: list[str] = []
    failure = RuntimeError("MPS backend out of memory")

    def load_model(
        _model_id: str, *, revision: str | None, device: str, batch_size: int
    ) -> ViTRegionEncoder:
        del revision
        attempts.append(device)
        if device == "mps":
            raise failure
        return ViTRegionEncoder(
            ViTModel(
                ViTConfig(
                    image_size=32,
                    patch_size=8,
                    hidden_size=16,
                    num_hidden_layers=1,
                    num_attention_heads=2,
                    intermediate_size=24,
                ),
                add_pooling_layer=False,
            ),
            ViTImageProcessor(size={"height": 32, "width": 32}),
            device=device,
            batch_size=batch_size,
        )

    monkeypatch.setattr(helpers.ViTRegionEncoder, "from_pretrained", load_model)
    with pytest.warns(RuntimeWarning, match="using CPU"):
        _, runtime = helpers.load_vit(Config(feature_batch_size=2))
    np.testing.assert_equal(attempts, ["mps", "cpu"])
    np.testing.assert_equal(runtime.device, "cpu")
    np.testing.assert_equal(runtime.fallback_reason is not None, desired=True)

    attempts.clear()
    with pytest.raises(RuntimeError, match="MPS backend out of memory"):
        helpers.load_vit(Config(feature_device="mps", feature_batch_size=2))
    np.testing.assert_equal(attempts, ["mps"])

    attempts.clear()
    failure = RuntimeError("checkpoint index is corrupt")
    with pytest.raises(RuntimeError, match="checkpoint index is corrupt"):
        helpers.load_vit(Config(feature_batch_size=2))
    np.testing.assert_equal(attempts, ["mps"])


@pytest.mark.parametrize("peak", [0.0, 1e-18, 3e-4])
def test_squared_error_plot_includes_zero_and_all_nonnegative_values(peak: float) -> None:
    benchmarks = pd.DataFrame(
        [
            {
                "mode": mode,
                "index": index,
                "output": "EU",
                "budget": budget,
                "mse": value if index == "k-SII" else 0.1 * value,
            }
            for mode in MODES
            for index in ("SV", "k-SII")
            for budget, value in ((64, peak), (512, 0.0))
        ]
    )
    figure = plot_approximation(benchmarks)
    try:
        assert figure.axes[0].get_ylim() == figure.axes[1].get_ylim()
        for axis in figure.axes:
            lower, upper = axis.get_ylim()
            assert lower == 0 and upper > peak
            assert all(not line.get_clip_on() for line in axis.lines)
    finally:
        plt.close(figure)
