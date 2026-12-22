"""Offline checks for verified labels, shared predictions, and complete scalar games."""

from __future__ import annotations

import json
from dataclasses import replace
from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import numpy as np
import pytest
import torch
from experiments.multilabel_image_uncertainty import model, reporting
from transformers import ViTConfig, ViTForImageClassification, ViTImageProcessor

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path


@pytest.fixture
def cpu_threads() -> Iterator[None]:
    """Keep short CPU tests from oversubscribing a test runner's processors."""
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


def test_masked_bce_ignores_unknown_and_only_changes_known_logits() -> None:
    logits = torch.tensor([[2.0, -70.0], [100.0, -1.0]], requires_grad=True)
    targets = torch.tensor([[1.0, -1.0], [torch.nan, 0.0]])
    loss = model.masked_bce(logits, targets)
    torch.testing.assert_close(
        loss, torch.nn.functional.softplus(torch.tensor([-2.0, -1.0])).mean()
    )
    loss.backward()
    assert logits.grad is not None
    torch.testing.assert_close(logits.grad[[0, 1], [1, 0]], torch.zeros(2))
    assert logits.grad[0, 0] < 0 < logits.grad[1, 1]
    unknown = model.masked_bce(logits, torch.full_like(targets, -1))
    torch.testing.assert_close(unknown, torch.zeros(()))


def test_quantification_respects_binary_label_axis() -> None:
    estimates = model.quantify_members(
        np.array([[[0.0, 0.5], [0.2, 0.8]], [[1.0, 0.5], [0.8, 0.8]]], dtype=np.float64)
    )
    assert all(value.shape == (2, 2) for value in estimates.values())
    np.testing.assert_allclose(estimates["probability"], [[0.5, 0.5], [0.5, 0.8]])
    assert estimates["epistemic"][0, 0] == pytest.approx(np.log(2))
    assert estimates["aleatoric"][0, 1] == pytest.approx(np.log(2))
    np.testing.assert_allclose(estimates["epistemic"][:, 1], 0, atol=1e-14)
    np.testing.assert_allclose(
        estimates["total"], estimates["aleatoric"] + estimates["epistemic"], atol=1e-14
    )


def test_load_encoder_falls_back_only_for_auto_backend_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    native = ViTForImageClassification(
        ViTConfig(
            image_size=16,
            patch_size=4,
            hidden_size=12,
            num_hidden_layers=1,
            num_attention_heads=3,
            intermediate_size=24,
        )
    )
    processor = ViTImageProcessor(size={"height": 16, "width": 16})
    encoder = model.ViTRegionEncoder(native.vit, processor)
    attempts = []

    def load(
        config: model.Config, device: str
    ) -> tuple[model.ViTRegionEncoder, ViTForImageClassification, ViTImageProcessor]:
        attempts.append(device)
        if device == "mps":
            msg = "MPS op not implemented"
            raise RuntimeError(msg)
        return encoder, native, processor

    monkeypatch.setattr(model, "_load_backbone", load)
    monkeypatch.setattr(model, "select_feature_device", lambda requested: "mps")
    with pytest.warns(RuntimeWarning, match="using CPU"):
        loaded = model.load_encoder(model.Config())
    assert attempts == ["mps", "cpu"]
    assert loaded.runtime.device == "cpu"
    assert loaded.runtime.fallback_reason is not None
    with pytest.raises(RuntimeError, match="MPS op not implemented"):
        model.load_encoder(model.Config(feature_device="mps"))


def test_trained_heads_shared_coalition_samples_and_reports(
    tmp_path: Path, cpu_threads: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = model.Config(
        model_id=str(tmp_path / "checkpoint"),
        model_revision="offline-test",
        feature_device="cpu",
        feature_batch_size=3,
        grid=(2, 2),
        modes=("remove", "mask", "blur"),
        budgets=(16,),
        benchmark_seeds=(7,),
        hidden_size=6,
        max_epochs=2,
        batch_size=3,
        mc_samples=4,
    )
    rng = np.random.default_rng(42)
    images = [rng.integers(0, 256, (12, 14, 3), dtype=np.uint8) for _ in range(10)]
    labels = np.array(
        [
            [0, 0],
            [1, 1],
            [0, 1],
            [1, 0],
            [-1, 1],
            [0, 0],
            [1, 1],
            [0, 1],
            [1, 0],
            [-1, -1],
        ]
    )
    ids = tuple(f"test-image-{i}" for i in range(len(images)))
    native = ViTForImageClassification(
        ViTConfig(
            image_size=16,
            patch_size=4,
            hidden_size=12,
            num_hidden_layers=1,
            num_attention_heads=3,
            intermediate_size=24,
            num_labels=3,
        )
    )
    native.save_pretrained(config.model_id)
    ViTImageProcessor(size={"height": 16, "width": 16}).save_pretrained(config.model_id)
    loaded = model.load_encoder(config)
    assert loaded.runtime.device == "cpu"
    assert not any(parameter.requires_grad for parameter in loaded.native_model.parameters())
    initial_features = model.image_features(
        tmp_path, loaded.encoder, loaded.runtime, config, image_ids=ids, image_at=images.__getitem__
    )
    with torch.inference_mode():
        pixels = loaded.processor(images[0], return_tensors="pt")["pixel_values"]
        expected = loaded.native_model(pixel_values=pixels).logits
        actual = loaded.native_model.classifier(initial_features[:1])
    torch.testing.assert_close(actual, expected)
    heads = model.fit_heads(
        tmp_path, initial_features, labels, list(range(5)), list(range(5, 9)), config, image_ids=ids
    )
    warmed = model.fit_heads(
        tmp_path, initial_features, labels, list(range(5)), list(range(5, 9)), config, image_ids=ids
    )
    assert len(heads.checkpoints) == 3
    assert warmed.loaded_from_cache and warmed.fingerprint == heads.fingerprint

    changed = labels.copy()
    changed[5, 0] = 1
    refreshed = model.fit_heads(
        tmp_path,
        initial_features,
        changed,
        list(range(5)),
        list(range(5, 9)),
        config,
        image_ids=ids,
    )
    assert not refreshed.loaded_from_cache

    first = heads.model[0]
    assert isinstance(first, torch.nn.Sequential)
    first.train()
    first[0].eval()
    flags = [m.training for m in first.modules()]
    rng_state = torch.get_rng_state()
    mc = model.member_probabilities(heads, initial_features, config, method="mc_dropout")
    longer = model.member_probabilities(
        heads, initial_features.flip(0), config, method="mc_dropout", mc_samples=8
    )
    np.testing.assert_array_equal(mc, longer[:4, ::-1])
    for start in range(0, len(images), 3):
        part = initial_features[start : start + 3]
        np.testing.assert_array_equal(
            mc[:, start : start + 3],
            model.member_probabilities(heads, part, config, method="mc_dropout"),
        )
    torch.testing.assert_close(rng_state, torch.get_rng_state())
    assert [m.training for m in first.modules()] == flags

    sparse = np.array([[True, True, True, True], [False, False, False, False]])
    _, gray = model.coalition_features(
        tmp_path,
        loaded.encoder,
        loaded.runtime,
        config,
        image_id=ids[-1],
        image=images[-1],
        mode="gray",
        coalitions=sparse,
    )
    _, cached_gray = model.coalition_features(
        tmp_path,
        loaded.encoder,
        loaded.runtime,
        config,
        image_id=ids[-1],
        image=images[-1],
        mode="gray",
        coalitions=sparse,
    )
    assert cached_gray.loaded_from_cache
    torch.testing.assert_close(gray.inputs(sparse[::-1]), cached_gray.features.flip(0).double())
    explanations = model.explain_image(
        tmp_path, loaded.encoder, loaded.runtime, config, heads, image_id=ids[-1], image=images[-1]
    )
    assert len(explanations) == 6 and all(len(item.games) == 8 for item in explanations)
    assert all(len(item.table.coalitions) == 16 for item in explanations)
    assert explanations[0].table is explanations[1].table
    assert not np.array_equal(
        explanations[0].member_probabilities[0], explanations[0].member_probabilities[1]
    )
    benchmark = model.approximation_benchmarks(explanations, config)
    assert len(benchmark) == 96
    assert set(benchmark["scored_order"]) == {1, 2}
    np.testing.assert_allclose(benchmark["mse"], 0, atol=1e-14)
    names = ("Dog with a deliberately long display name for wrapping", "Guitar")
    attribution_figure = reporting.plot_explanations(
        explanations,
        names,
        method="ensemble",
        target_id=0,
        overlay_image=True,
        show_region_ids=True,
    )
    attribution_axis = attribution_figure.axes[1]
    numeric_map, background = attribution_axis.images
    score_pixels, photo_pixels = numeric_map.get_array(), background.get_array()
    assert score_pixels is not None and score_pixels.ndim == 2
    assert photo_pixels is not None and photo_pixels.shape[-1] == 3
    assert [label.get_text() for label in attribution_axis.texts] == ["0", "1", "2", "3"]
    for figure in (
        attribution_figure,
        reporting.plot_interactions(explanations, names, method="mc_dropout", target_id=1),
        reporting.plot_prediction_members(explanations, names),
    ):
        figure.canvas.draw()
        plt.close(figure)
    single = model.explain_image(
        tmp_path,
        loaded.encoder,
        loaded.runtime,
        replace(config, modes=("mask",)),
        heads,
        image_id=ids[-1],
        image=images[-1],
        target_ids=(1,),
    )
    assert len(single) == 2 and all(item.mode == "mask" for item in single)
    for figure in (
        reporting.plot_prediction_members(single, names),
        reporting.plot_interactions(single, names, method="mc_dropout", target_id=1),
        reporting.plot_explanations(single, names, method="ensemble", target_id=1),
    ):
        figure.canvas.draw()
        plt.close(figure)
    (tmp_path / f"{tmp_path.name}.ipynb").write_text(json.dumps({"cells": []}))
    summary = reporting.export_results(
        tmp_path,
        explanations,
        benchmark,
        config,
        loaded.runtime,
        heads,
        names,
        training_manifest_sha256="training-set-fixture-identity",
        true_targets={ids[-1]: [-1, -1]},
    )
    assert len(summary) == 12
    assert (summary["probability_units"] == "probability").all()
    assert (summary["epistemic_units"] == "nats").all()
    output = tmp_path / "outputs"
    games = list((output / "games").glob("*.npz"))
    assert len(games) == len(explanations)
    sample_counts = {"ensemble": len(config.head_seeds), "mc_dropout": config.mc_samples}
    for path in games:
        with np.load(path, allow_pickle=False) as archive:
            sample_count = sample_counts[str(archive["method"])]
            assert archive["member_probabilities"].shape == (sample_count, 16, 2)
            assert archive["label_names"].tolist() == list(names)
            assert archive["coalitions"].shape == (16, 4)
            assert archive["label_0_member_ids"].shape == (sample_count,)
            assert archive["label_1_entropy_k-SII_values"].shape == (sample_count, 10)
            permuted = rng.permutation(16)
            np.testing.assert_array_equal(archive["mask_ids"][permuted], permuted)
            np.testing.assert_allclose(
                archive["label_1_probability_scores"][:, permuted],
                archive["member_probabilities"][:, permuted, 1],
            )
    metadata = json.loads((output / "summary.json").read_text())
    assert metadata["training_manifest_sha256"] == "training-set-fixture-identity"
    assert metadata["head_fingerprint"] == heads.fingerprint

    def unexpected_encoder_call(*args: object, **kwargs: object) -> np.ndarray:
        pytest.fail(f"Warm cache performed an unexpected model call: {args}, {kwargs}")

    monkeypatch.setattr(loaded.encoder, "encode_images", unexpected_encoder_call)
    warm_features = model.image_features(
        tmp_path, loaded.encoder, loaded.runtime, config, image_ids=ids, image_at=images.__getitem__
    )
    torch.testing.assert_close(initial_features, warm_features)
