"""Measure predictions of individual labels and simultaneous detection."""

from __future__ import annotations

from statistics import NormalDist
from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import MaxNLocator
from probly.metrics import brier_loss_per_instance, log_loss_per_instance
from sklearn.metrics import average_precision_score, confusion_matrix, roc_curve

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from matplotlib.figure import Figure
    from numpy.typing import NDArray


STATE_NAMES = ("Neither", "Dog only", "Guitar only", "Both")


def choose_thresholds(
    targets: NDArray[np.int_], scores: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Maximize balanced accuracy per label on known validation labels.

    Ties select the threshold closest to 0.5. Decisions use a score greater than or equal
    to the threshold. A threshold above 1 represents an always-negative decision.
    """
    selected = []
    for label in range(targets.shape[1]):
        known = targets[:, label] >= 0
        truth = targets[known, label]
        if len(np.unique(truth)) != 2:
            msg = f"Validation label {label} needs positive and negative examples."
            raise ValueError(msg)
        false_positive, true_positive, thresholds = roc_curve(
            truth, scores[known, label], drop_intermediate=False
        )
        thresholds = np.where(np.isfinite(thresholds), thresholds, np.nextafter(1.0, np.inf))
        gain = true_positive - false_positive
        best = thresholds[np.isclose(gain, gain.max(), rtol=0.0, atol=1e-12)]
        selected.append(float(best[np.abs(best - 0.5).argmin()]))
    return np.asarray(selected)


def binary_losses(
    truth: NDArray[np.int_], scores: NDArray[np.float64]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return elementwise binary log-loss and Brier score for known targets."""
    if (
        truth.shape != scores.shape
        or not np.isin(truth, (0, 1)).all()
        or not np.isfinite(scores).all()
        or np.any((scores < 0) | (scores > 1))
    ):
        msg = "Expected a probability in [0, 1] for every verified binary target."
        raise ValueError(msg)
    probabilities = np.stack((1.0 - scores, scores), axis=-1)
    nll = np.asarray(log_loss_per_instance(probabilities, truth), dtype=np.float64)
    # The categorical score sums both outcomes. The binary convention counts just presence.
    brier = np.asarray(brier_loss_per_instance(probabilities, truth), dtype=np.float64) / 2.0
    return nll, brier


def label_metrics(
    labels: Sequence[str],
    targets: NDArray[np.int_],
    predictions: Mapping[str, NDArray[np.float64]],
) -> pd.DataFrame:
    """Summarize proper scores and average precision on verified test labels only."""
    rows: list[dict[str, str | int | float]] = []
    for method, probabilities in predictions.items():
        for label, name in enumerate(labels):
            known = targets[:, label] >= 0
            truth = targets[known, label]
            p = probabilities[known, label]
            n_positive = int(truth.sum())
            if not 0 < n_positive < len(truth):
                msg = f"Test label {name} needs known positive and negative examples."
                raise ValueError(msg)
            nll, brier = binary_losses(truth, p)
            rows.append(
                {
                    "method": method,
                    "label": name,
                    "positives": n_positive,
                    "negatives": len(truth) - n_positive,
                    "unknown": int((~known).sum()),
                    "log_loss_nats": float(nll.mean()),
                    "brier": float(brier.mean()),
                    "average_precision": float(average_precision_score(truth, p)),
                }
            )
    return pd.DataFrame(rows)


def wilson_interval(successes: int, observations: int) -> tuple[float, float]:
    """Return the two-sided 95% Wilson score interval for a binomial proportion."""
    if not 0 <= successes <= observations or observations == 0:
        msg = "Wilson intervals require valid counts and at least one observation."
        raise ValueError(msg)
    p = successes / observations
    z = NormalDist().inv_cdf(0.975)
    adjustment = z**2 / observations
    center = (p + adjustment / 2) / (1 + adjustment)
    radius = z * np.sqrt((p * (1 - p) + adjustment / 4) / observations) / (1 + adjustment)
    return (
        0.0 if successes == 0 else center - radius,
        1.0 if successes == observations else center + radius,
    )


def label_states(targets: NDArray[np.int_]) -> NDArray[np.int_]:
    """Encode two known Dog/Guitar label bits as indices into STATE_NAMES."""
    if targets.ndim != 2 or targets.shape[1] != 2 or not np.isin(targets, (0, 1)).all():
        msg = "Joint detection requires two fully annotated binary labels per image."
        raise ValueError(msg)
    return targets[:, 0] + 2 * targets[:, 1]


def joint_detection(
    targets: NDArray[np.int_],
    predictions: Mapping[str, NDArray[np.float64]],
    thresholds: Mapping[str, NDArray[np.float64]],
) -> tuple[pd.DataFrame, dict[str, NDArray[np.int_]]]:
    """Report simultaneous yes decisions using validation thresholds and true state."""
    expected = label_states(targets)
    confusions: dict[str, NDArray[np.int_]] = {}
    rows: list[dict[str, str | int | float]] = []
    for method, scores in predictions.items():
        predicted = label_states((scores >= thresholds[method]).astype(int))
        matrix = confusion_matrix(expected, predicted, labels=np.arange(len(STATE_NAMES)))
        confusions[method] = matrix
        for state, name in enumerate(STATE_NAMES):
            count = int(matrix[state].sum())
            both_yes = int(matrix[state, -1])
            lower, upper = wilson_interval(both_yes, count)
            rows.append(
                {
                    "method": method,
                    "true_state": name,
                    "images": count,
                    "predicted_both": both_yes,
                    "rate": both_yes / count,
                    "wilson_95_low": lower,
                    "wilson_95_high": upper,
                }
            )
    return pd.DataFrame(rows), confusions


def plot_joint_confusions(confusions: Mapping[str, NDArray[np.int_]]) -> Figure:
    """Display counts on a common scale for the ensemble and MC classifier."""
    fig, axes = plt.subplots(
        1, len(confusions), figsize=(5 * len(confusions), 4.7), squeeze=False, layout="constrained"
    )
    vmax = max(int(matrix.max()) for matrix in confusions.values())
    for ax, (method, matrix) in zip(axes.flat, confusions.items(), strict=True):
        image = ax.imshow(matrix, vmin=0, vmax=vmax, cmap="Blues")
        for (row, column), count in np.ndenumerate(matrix):
            ax.text(
                column,
                row,
                str(count),
                ha="center",
                va="center",
                color="white" if count > vmax / 2 else "black",
            )
        ax.set(
            xticks=range(4),
            xticklabels=STATE_NAMES,
            yticks=range(4),
            yticklabels=STATE_NAMES,
            title="MC Dropout" if method == "mc_dropout" else method.title(),
            xlabel="Predicted state",
            ylabel="True state",
        )
        ax.tick_params(axis="x", labelrotation=25)
    fig.colorbar(
        image,
        ax=axes.ravel().tolist(),
        label="Images",
        shrink=0.75,
        ticks=MaxNLocator(integer=True, nbins=7),
    )
    return fig
