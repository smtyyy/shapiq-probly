"""Measure label predictions, simultaneous detection and paired masking effects."""

from __future__ import annotations

from statistics import NormalDist
from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import MaxNLocator
from probly.metrics import brier_loss_per_instance, log_loss_per_instance
from sklearn.metrics import average_precision_score, confusion_matrix, roc_curve

from shapiq import get_explicit_subsets

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from matplotlib.figure import Figure
    from numpy.typing import NDArray

    from shapiq.typing import CoalitionMatrix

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


def paired_coalitions(grid: tuple[int, int], *, seed: int, per_size: int = 3) -> CoalitionMatrix:
    """Fix the same unique masks for every image and strategy, including both endpoints."""
    n_players = grid[0] * grid[1]
    rng = np.random.default_rng(seed)
    sequences = []
    for size in range(n_players + 1):
        possible = get_explicit_subsets(n_players, [size])
        rows = np.sort(rng.choice(len(possible), size=min(per_size, len(possible)), replace=False))
        sequences.append(possible[rows])
    return np.vstack(sequences)


def masking_metrics(
    labels: Sequence[str],
    image_id: str,
    targets: Sequence[int],
    strategy: str,
    method: str,
    coalitions: CoalitionMatrix,
    scores: NDArray[np.float64],
    thresholds: NDArray[np.float64],
) -> pd.DataFrame:
    """Store paired mask-level outcomes against full-image labels and full scores."""
    full = scores[coalitions.all(axis=1)]
    if len(full) != 1:
        msg = "The paired evaluation requires one fully visible coalition."
        raise ValueError(msg)
    rows = []
    for label, (name, value) in enumerate(zip(labels, targets, strict=True)):
        if value == -1:
            continue
        p = scores[:, label]
        nll, brier = binary_losses(np.full(len(p), value), p)
        rows.append(
            pd.DataFrame(
                {
                    "image_id": image_id,
                    "mask_row": np.arange(len(coalitions)),
                    "visible_regions": coalitions.sum(axis=1),
                    "strategy": strategy,
                    "method": method,
                    "label": name,
                    "target": value,
                    "probability": p,
                    "log_loss_nats": nll,
                    "brier": brier,
                    "correct": (p >= thresholds[label]) == value,
                    "abs_change_from_full": np.abs(p - full[0, label]),
                }
            )
        )
    return pd.concat(rows, ignore_index=True)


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


def plot_masking(summary: pd.DataFrame, labels: Sequence[str], method: str) -> Figure:
    """Show one method's paired masking effects using limits shared across methods."""
    metrics = {
        "log_loss_nats": "Log-loss (nats)",
        "brier": "Brier score",
        "abs_change_from_full": "|Δp| from full image",
    }
    fig, axes = plt.subplots(
        len(labels),
        len(metrics),
        figsize=(12, 6),
        squeeze=False,
        sharex=True,
        sharey="col",
        layout="constrained",
    )
    styles = {"blur": "-", "gray": "--", "mask": ":", "remove": "-."}
    selected = summary.loc[summary["method"] == method]
    for row, label in enumerate(labels):
        for column, (metric, title) in enumerate(metrics.items()):
            ax = axes[row, column]
            for strategy, group in selected.loc[selected["label"] == label].groupby("strategy"):
                ax.plot(
                    group["visible_regions"],
                    group[metric],
                    marker=".",
                    linestyle=styles[str(strategy)],
                    label=str(strategy),
                )
            minimum, maximum = float(summary[metric].min()), float(summary[metric].max())
            margin = max((maximum - minimum) * 0.06, 1e-10)
            ax.set(
                title=title if row == 0 else "",
                ylabel=label if column == 0 else "",
                ylim=(minimum - margin, maximum + margin),
            )
            if row == len(labels) - 1:
                ax.set_xlabel("Visible regions")
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    handles, names = axes[0, -1].get_legend_handles_labels()
    fig.legend(handles, names, title="Intervention", loc="outside lower center", ncols=4)
    title = "MC Dropout" if method == "mc_dropout" else method.title()
    fig.suptitle(f"Paired masking outcomes · {title}")
    return fig
