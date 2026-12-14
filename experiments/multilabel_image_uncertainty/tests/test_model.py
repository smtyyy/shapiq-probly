"""Offline checks for verified labels and shared predictions."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest
import torch
from experiments.multilabel_image_uncertainty import model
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


def test_trained_heads_reuse_features_and_preserve_mc_samples(
    tmp_path: Path, cpu_threads: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = model.Config(
        model_id=str(tmp_path / "checkpoint"),
        model_revision="offline-test",
        feature_device="cpu",
        feature_batch_size=3,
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

    def unexpected_encoder_call(*args: object, **kwargs: object) -> np.ndarray:
        pytest.fail(f"Warm cache performed an unexpected model call: {args}, {kwargs}")

    monkeypatch.setattr(loaded.encoder, "encode_images", unexpected_encoder_call)
    warm_features = model.image_features(
        tmp_path, loaded.encoder, loaded.runtime, config, image_ids=ids, image_at=images.__getitem__
    )
    torch.testing.assert_close(initial_features, warm_features)
