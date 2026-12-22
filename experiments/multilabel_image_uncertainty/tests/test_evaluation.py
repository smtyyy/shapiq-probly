"""Check the label-specific and simultaneous decisions on small known examples."""

from __future__ import annotations

import numpy as np
import pytest
from experiments.multilabel_image_uncertainty.evaluation import (
    STATE_NAMES,
    binary_losses,
    choose_thresholds,
    joint_detection,
    label_metrics,
    masking_metrics,
    paired_coalitions,
    wilson_interval,
)


def test_targets_and_thresholds_are_label_specific() -> None:
    targets = np.array([[0, -1], [1, 0], [1, 1], [-1, 1]])
    predictions = np.array([[0.1, 0.99], [0.7, 0.4], [0.9, 0.9], [0.0, 0.8]])
    thresholds = choose_thresholds(targets, predictions)
    np.testing.assert_array_equal(thresholds, [0.7, 0.8])
    report = label_metrics(("Dog", "Guitar"), targets, {"ensemble": predictions})
    np.testing.assert_array_equal(report["positives"], [2, 2])
    np.testing.assert_array_equal(report["negatives"], [1, 1])
    np.testing.assert_array_equal(report["unknown"], [1, 1])
    np.testing.assert_array_equal(report["average_precision"], [1.0, 1.0])


def test_simultaneous_detection_uses_fixed_validation_thresholds() -> None:
    targets = np.array([[0, 0], [1, 0], [0, 1], [1, 1]])
    scores = np.array([[0.7, 0.8], [0.8, 0.1], [0.1, 0.9], [0.8, 0.5]])
    rows, matrices = joint_detection(
        targets, {"ensemble": scores}, {"ensemble": np.array([0.6, 0.7])}
    )
    assert tuple(rows["true_state"]) == STATE_NAMES
    np.testing.assert_array_equal(rows["predicted_both"], [1, 0, 0, 0])
    np.testing.assert_array_equal(matrices["ensemble"].argmax(axis=1), [3, 1, 2, 1])
    np.testing.assert_allclose(wilson_interval(15, 30), (0.332, 0.668), atol=0.001)


def test_binary_losses_count_presence_once_and_require_verified_targets() -> None:
    scores = np.array([0.25, 0.75])
    nll, brier = binary_losses(np.array([0, 1]), scores)
    np.testing.assert_allclose(nll, [-np.log(0.75)] * 2)
    np.testing.assert_allclose(brier, [0.25**2] * 2)
    with pytest.raises(ValueError, match="verified binary"):
        binary_losses(np.array([1, -1]), scores)


def test_paired_coalitions_and_loss_use_the_full_image_reference() -> None:
    coalitions = paired_coalitions((3, 3), seed=17)
    assert coalitions.shape == (26, 9)
    np.testing.assert_array_equal(coalitions, paired_coalitions((3, 3), seed=17))
    assert len(np.unique(coalitions, axis=0)) == len(coalitions)
    assert not coalitions[0].any()
    assert coalitions[-1].all()
    probs = np.linspace(0.1, 0.9, len(coalitions))
    result = masking_metrics(
        ("Dog", "Guitar"),
        "image",
        (1, -1),
        "remove",
        "ensemble",
        coalitions,
        np.column_stack((probs, probs)),
        np.array([0.5, 0.5]),
    )
    assert set(result["label"]) == {"Dog"}
    assert result["mask_id"].nunique() == len(coalitions)
    reordered = result.sample(frac=1, random_state=5)
    recovered = (reordered["mask_id"].to_numpy()[:, None] & (1 << np.arange(8, -1, -1))) > 0
    np.testing.assert_array_equal(recovered, coalitions[reordered["mask_row"]])
    assert result.iloc[-1]["abs_change_from_full"] == 0.0
    np.testing.assert_allclose(result.iloc[0]["abs_change_from_full"], 0.8)
    np.testing.assert_allclose(result.iloc[0]["log_loss_nats"], -np.log(0.1))
