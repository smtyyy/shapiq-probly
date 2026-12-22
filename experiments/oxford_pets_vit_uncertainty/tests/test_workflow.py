"""Exercise the ViT/head/game/benchmark composition offline with a tiny real Transformer."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import numpy as np
import pytest
import torch
from experiments._shared.explanations import approximation_errors
from experiments._shared.member_plot import plot_members
from experiments._shared.regions import coalition_rows
from experiments._shared.runtime import RuntimeInfo
from experiments.oxford_pets_vit_uncertainty.helpers import (
    approximation_benchmarks,
    bind_mode,
    coalition_table,
    explain_table,
    quality_coalitions,
    verify_online_game,
)
from experiments.oxford_pets_vit_uncertainty.reporting import (
    plot_explanations,
    plot_interactions,
    score_limits,
)
from experiments.oxford_pets_vit_uncertainty.training import (
    MODES,
    Config,
    fit_heads,
    mean_probabilities,
)
from transformers import ViTConfig, ViTImageProcessor, ViTModel

from shapiq import InteractionValues
from shapiq_games.vision import ViTRegionEncoder

if TYPE_CHECKING:
    from pathlib import Path

    from experiments._shared.oxford import PreparedData

    from shapiq.typing import InteractionScores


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
        mc_samples=4,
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
        explanation = explain_table(
            "test_image",
            mode,
            target,
            0,
            bound,
            table,
            heads,
            config,
            coverage="full",
            method="ensemble",
        )
        verify_online_game(explanation, heads, config)
        dropout = explain_table(
            "test_image",
            mode,
            target,
            0,
            bound,
            table,
            heads,
            config,
            coverage="full",
            method="mc_dropout",
        )
        verify_online_game(dropout, heads, config)
        assert np.any(dropout.analysis.member_scores["probability"].std(axis=0) > 0)
        query = table.coalitions[[10, 0, 3, 10, 15]]
        for name, scores in dropout.analysis.member_scores.items():
            for i, member in enumerate(dropout.analysis.member_ids):
                view = dropout.analysis.games["total"].for_output(name, member=member)
                view.clear_cache()
                observed = np.concatenate((view(query[:2]), view(query[2:])))
                np.testing.assert_array_equal(observed, scores[i, coalition_rows(query)])
        archive = tmp_path / f"{mode}.npz"
        np.savez_compressed(archive, **dropout.analysis.archive(), allow_pickle=False)
        with np.load(archive, allow_pickle=False) as saved:
            assert saved["member_ids"].tolist() == list(dropout.analysis.member_ids)
            for name in ("entropy", "probability"):
                for index in ("SV", "k-SII"):
                    key = f"{name}_{index}"
                    values = saved[f"{key}_values"]
                    np.testing.assert_allclose(values.mean(axis=0), saved[f"{key}_mean"])
                    np.testing.assert_allclose(values.std(axis=0), saved[f"{key}_std"])
                    np.testing.assert_allclose(
                        saved[f"{key}_baselines"], saved[f"{name}_scores"][:, 0]
                    )
        if mode == "remove":
            limits = score_limits([explanation])
            for figure in (
                plot_members(bound, explanation.analysis, dropout.analysis, title="Offline"),
                plot_explanations([explanation], data["classes"], limits),
                plot_interactions([explanation], limits),
            ):
                figure.canvas.draw()
                plt.close(figure)
            benchmark = approximation_benchmarks(explanation, config)
            assert len(benchmark) == 10
            assert set(benchmark["scored_order"]) == {1, 2}
            np.testing.assert_allclose(benchmark["rmse"], 0, atol=1e-6)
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


def test_numerical_control_scores_each_unordered_pair_once() -> None:
    actual: InteractionScores = {(0,): 5.0, (1,): 0.1, (0, 1): 0.2}
    estimated: InteractionScores = {(0,): -12.0, (1,): 11.0, (0, 1): -0.3}
    truth = InteractionValues(actual, index="k-SII", min_order=1, max_order=2, n_players=2)
    estimate = InteractionValues(
        estimated,
        index="k-SII",
        min_order=1,
        max_order=2,
        n_players=2,
    )
    errors = approximation_errors(truth, estimate, order=2)
    assert errors["rmse"] == pytest.approx(0.5)
    assert errors["signed_error"] == pytest.approx(-0.5)
    assert errors["sign_agreement"] == 0
