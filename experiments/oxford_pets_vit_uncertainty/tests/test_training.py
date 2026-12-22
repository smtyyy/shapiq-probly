"""Check runtime selection, split isolation, cache invalidation and region ordering."""

from __future__ import annotations

from dataclasses import replace
from itertools import product
from typing import TYPE_CHECKING

import numpy as np
import pytest
import torch
from experiments._shared import runtime
from experiments._shared.regions import all_coalitions, coalition_rows, exact_plot_values
from experiments.oxford_pets_vit_uncertainty.training import Config, fit_heads, training_indices
from transformers import ViTConfig, ViTImageProcessor, ViTModel

from shapiq import InteractionValues
from shapiq_games.vision import ViTRegionEncoder

if TYPE_CHECKING:
    from pathlib import Path

    from experiments._shared.oxford import PreparedData

    from shapiq.typing import InteractionScores


def _availability(
    monkeypatch: pytest.MonkeyPatch,
    *,
    cuda: bool = False,
    mps: bool = False,
    mps_built: bool = True,
) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2 if cuda else 0)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: mps)
    monkeypatch.setattr(torch.backends.mps, "is_built", lambda: mps_built)


@pytest.mark.parametrize(
    ("cuda", "mps", "mps_built", "expected"),
    [
        (True, True, True, "cuda:0"),
        (False, True, True, "mps"),
        (False, False, True, "cpu"),
        (False, False, False, "cpu"),
    ],
)
def test_auto_selects_a_usable_backend_in_priority_order(
    monkeypatch: pytest.MonkeyPatch, *, cuda: bool, mps: bool, mps_built: bool, expected: str
) -> None:
    _availability(monkeypatch, cuda=cuda, mps=mps, mps_built=mps_built)
    assert runtime.select_feature_device("auto") == expected
    assert runtime.available_feature_backends()["mps"] is mps


@pytest.mark.parametrize("requested", ["cpu", "mps", "cuda:1"])
def test_explicit_device_selection_overrides_the_automatic_preference(
    monkeypatch: pytest.MonkeyPatch, requested: str
) -> None:
    _availability(monkeypatch, cuda=True, mps=True)
    assert runtime.select_feature_device(requested) == requested


@pytest.mark.parametrize("requested", ["mps", "cuda", "cuda:0"])
def test_explicit_unavailable_devices_raise_instead_of_silently_selecting_cpu(
    monkeypatch: pytest.MonkeyPatch, requested: str
) -> None:
    _availability(monkeypatch, cuda=False, mps=False, mps_built=True)
    with pytest.raises(ValueError):
        runtime.select_feature_device(requested)


def test_binary_feature_rows_and_exact_zero_scores() -> None:
    coalitions = all_coalitions(3)
    np.testing.assert_array_equal(coalitions, list(product((False, True), repeat=3)))
    np.testing.assert_array_equal(coalition_rows(coalitions[[7, 0, 4, 4]]), [7, 0, 4, 4])
    scores: InteractionScores = {(0,): 1.0}
    values = InteractionValues(scores, index="SV", min_order=1, max_order=1, n_players=2)
    assert exact_plot_values(values, 1).dict_values == {(0,): 1.0, (1,): 0.0}


def test_auto_device_fallback_is_verified_and_other_failures_propagate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from experiments.oxford_pets_vit_uncertainty import training

    monkeypatch.setattr(training, "select_feature_device", lambda requested: "mps")
    monkeypatch.setattr(training, "available_feature_backends", lambda: {"mps": True, "cpu": True})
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

    monkeypatch.setattr(training.ViTRegionEncoder, "from_pretrained", load_model)
    with pytest.warns(RuntimeWarning, match="using CPU"):
        _, runtime = training.load_vit(Config(feature_batch_size=2))
    np.testing.assert_equal(attempts, ["mps", "cpu"])
    np.testing.assert_equal(runtime.device, "cpu")
    np.testing.assert_equal(runtime.fallback_reason is not None, desired=True)

    attempts.clear()
    with pytest.raises(RuntimeError, match="MPS backend out of memory"):
        training.load_vit(Config(feature_device="mps", feature_batch_size=2))
    np.testing.assert_equal(attempts, ["mps"])

    attempts.clear()
    failure = RuntimeError("checkpoint index is corrupt")
    with pytest.raises(RuntimeError, match="checkpoint index is corrupt"):
        training.load_vit(Config(feature_batch_size=2))
    np.testing.assert_equal(attempts, ["mps"])


def test_coverage_and_label_changes_invalidate_only_affected_heads(tmp_path: Path) -> None:
    config = Config(scarce_per_breed=2, max_epochs=1)
    labels = torch.arange(20) % 2
    data: PreparedData = {
        "datasets": {},
        "identities": {"trainval": [f"image_{i}" for i in range(len(labels))]},
        "labels": {"trainval": labels},
        "classes": ["cat", "dog"],
        "train": torch.arange(16),
        "validation": torch.arange(16, 20),
    }
    scarce = training_indices(data, config, "scarce")
    torch.testing.assert_close(scarce, training_indices(data, config, "scarce"))
    assert set(scarce.tolist()) < set(data["train"].tolist())
    assert len(set(scarce.tolist())) == 4
    torch.testing.assert_close(labels[scarce].bincount(), torch.tensor([2, 2]))
    features = torch.arange(80, dtype=torch.float32).reshape(20, 4) / 80
    for coverage in ("full", "scarce"):
        assert not fit_heads(tmp_path, data, features, config, coverage=coverage).loaded_from_cache
    for coverage in ("full", "scarce"):
        assert fit_heads(
            tmp_path, data, features, replace(config, mc_seed=23), coverage=coverage
        ).loaded_from_cache
    labels[-1] = 0
    for coverage in ("full", "scarce"):
        assert not fit_heads(tmp_path, data, features, config, coverage=coverage).loaded_from_cache
    labels[0] = 1
    assert not fit_heads(tmp_path, data, features, config).loaded_from_cache
