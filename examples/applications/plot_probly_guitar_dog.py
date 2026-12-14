"""Explain where image predictions disagree
========================================

Two sets of predictions can give a dog the same mean probability of 50%.
Each prediction can be unsure, or the predictions can lean in opposite
directions. Aleatoric uncertainty (AU) measures the uncertainty within
each prediction. Epistemic uncertainty (EU) measures disagreement among
predictions. We explain probability and uncertainty for several objects in one image.

Run the example with the optional ``shapiq[probly]`` dependency. The image
and per-member predictions are local files in the example's ``data/``
directory.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import TYPE_CHECKING, cast

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patheffects import withStroke
from probly.decider import categorical_from_mean
from probly.quantification import decompose
from probly.representation.distribution import create_categorical_distribution
from probly.representation.sample import create_sample

import shapiq
from shapiq_benchmark import Benchmark, run
from shapiq_games.probly import ProblyGame, ProblyPredictor

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from probly.representation.distribution import CategoricalDistributionSample

# %%
# .. _probly-guitar-dog-example:
#
# Equal Probabilities, Different Uncertainty
# ------------------------------------------
#
# Think of a single label with two possible outcomes, absent and present.
# In one case both model members assign 50% to the label. In the other they
# assign 5% and 95%. Each pair of probabilities averages to 50%. The two
# cases are constructed here to make the difference visible.


def binary_sample(positive: np.ndarray) -> CategoricalDistributionSample:
    """Represent member, row and label axes as a sample of binary distributions."""
    outcomes = np.stack((1 - positive, positive), axis=-1)
    members = [create_categorical_distribution(member) for member in outcomes]
    return cast("CategoricalDistributionSample", create_sample(members, sample_axis=0))


example = np.array([[[0.50], [0.05]], [[0.50], [0.95]]])
sample = binary_sample(example)
uncertainty = decompose(sample, base=None)
mean_probability = categorical_from_mean(sample).probabilities[:, 0, 1]
au = np.asarray(uncertainty["aleatoric"])[:, 0]
eu = np.asarray(uncertainty["epistemic"])[:, 0]

np.testing.assert_allclose(mean_probability, [0.5, 0.5])
np.testing.assert_allclose(np.asarray(uncertainty["total"])[:, 0], au + eu)

cases = ["Both members unsure", "Members disagree"]
_, toy_ax = plt.subplots(figsize=(8, 2.6), layout="constrained")
toy_ax.barh(cases, au, color="#3679ae", label="Aleatoric (AU)")
toy_ax.barh(cases, eu, left=au, color="#c66c31", label="Epistemic (EU)")
toy_ax.set(xlim=(0, 0.73), xlabel="Entropy (nats)", title="Same mean probability of 50%")
toy_ax.invert_yaxis()
toy_ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.15), ncols=2)
plt.show()

# %%
# One Image, Several Targets
# --------------------------
#
# *Garage Solo* is an AI-generated image. Nine regions group the native
# ViT image patches. Three heads were trained on verified presence labels from
# Open Images. Every head sees features from the same
# frozen ViT-B/32. The ensemble samples the three fitted heads in evaluation
# mode. For MC dropout, probly samples one of those heads repeatedly with
# its trained dropout active. Each method estimates disagreement from its
# own prediction sample. The labels have separate presence probabilities
# and can be high at the same time. AU averages the entropy of individual predictions. EU
# measures their disagreement under the chosen head or dropout sample. The
# members share a frozen backbone, so this decomposition describes the
# predictions of these models.
#
# The local archive stores one presence probability per member or dropout draw,
# coalition, and label. The provenance file identifies the ViT revision, fitted
# heads, sampling settings, and array axes. This example reconstructs the probly
# representations from the archived predictions and runs without model weights,
# training data, or network access.
#
# To run a downloaded example, put the
# :download:`source PNG <../../../../examples/applications/data/garage_solo.png>`,
# :download:`prediction archive <../../../../examples/applications/data/garage_solo_predictions.npz>`,
# and :download:`provenance JSON <../../../../examples/applications/data/garage_solo_predictions.json>`
# in its ``data/`` directory.

example_dir = Path(__file__).parent if "__file__" in globals() else Path.cwd()
data_dir = example_dir / "data"
if not (data_dir / "garage_solo.png").is_file():
    data_dir = Path("examples/applications/data")
if not (data_dir / "garage_solo.png").is_file():
    msg = "Put the three Garage Solo files from the gallery in data/ next to this example."
    raise FileNotFoundError(msg)
image_path = data_dir / "garage_solo.png"
predictions_path = data_dir / "garage_solo_predictions.npz"
provenance = json.loads(predictions_path.with_suffix(".json").read_text(encoding="utf-8"))

for path, key in ((image_path, "image_sha256"), (predictions_path, "predictions_sha256")):
    if hashlib.sha256(path.read_bytes()).hexdigest() != provenance[key]:
        msg = f"The Garage Solo archive does not match {path.name}. Use the matching example files."
        raise ValueError(msg)

with np.load(predictions_path, allow_pickle=False) as archive:
    mode = archive["modes"].tolist().index("remove")
    labels = archive["labels"].tolist()
    image = archive["image"]
    regions = archive["regions"]
    coalitions = archive["coalitions"]
    methods = {
        "Ensemble": archive["ensemble_predictions"][mode],
        "MC dropout": archive["mc_dropout_predictions"][mode],
    }

n_players = coalitions.shape[1]
bit_weights = 1 << np.arange(n_players - 1, -1, -1)
np.testing.assert_equal(n_players, 9)
np.testing.assert_equal(labels, provenance["labels"])
np.testing.assert_array_equal(coalitions @ bit_weights, np.arange(2**n_players))
sample_sizes = [len(provenance["head_seeds"]), provenance["mc_samples"]]
for predictions, size in zip(methods.values(), sample_sizes, strict=True):
    np.testing.assert_equal(predictions.shape, (size, len(coalitions), len(labels)))
    if not np.all((predictions >= 0) & (predictions <= 1)):
        msg = "Each archived member must assign a probability in [0, 1] to each label."
        raise ValueError(msg)
print(f"Encoder: {provenance['model_id']} @ {provenance['model_revision']}")
print(f"Regions: {n_players} | Coalitions: {len(coalitions)}")
for name, probabilities in methods.items():
    print(f"{name}: {len(probabilities)} predictions per coalition")

prediction_columns = 2
prediction_rows = (len(labels) + prediction_columns - 1) // prediction_columns
prediction_figure, prediction_axes = plt.subplots(
    prediction_rows,
    prediction_columns,
    figsize=(9, 2.8 * prediction_rows),
    layout="constrained",
    squeeze=False,
)
for label_index, label in enumerate(labels):
    ax = prediction_axes.flat[label_index]
    for row, probabilities in enumerate(methods.values()):
        full = probabilities[:, -1, label_index]
        ax.scatter(full, row + np.linspace(-0.15, 0.15, len(full)), color="#3679ae", alpha=0.6)
        ax.scatter(full.mean(), row, color="black", marker="D", s=24, zorder=3)
    ax.set(title=label, xlabel="Probability of presence", xlim=(-0.03, 1.03), ylim=(-0.35, 1.35))
    ax.set_yticks(range(len(methods)), list(methods))
    ax.invert_yaxis()
for ax in prediction_axes.flat[len(labels) :]:
    ax.set_axis_off()
prediction_figure.suptitle("Full image: individual predictions in blue, means in black")
plt.show()

# %%
# Keep Selected Regions
# ---------------------
#
# The preceding plot spreads individual predictions vertically for legibility.
# Read their probabilities from the horizontal axis.
#
# In the token removal game, a coalition keeps only its visible patch
# tokens and the class token. The numbers identify the same regions in every
# panel. Gray marks regions whose tokens leave the sequence. The head and hat
# occupy region 1. The guitar spans regions 4, 5, and 6. Each label keeps its
# meaning across the coalitions. The empty coalition passes the class token
# alone and gives the reference score for this intervention.

head = (1,)
guitar = (4, 5, 6)
selections = {
    "Full image": tuple(range(n_players)),
    "Head and hat": head,
    "Guitar patches": guitar,
    "Head, hat and guitar": head + guitar,
}
row_boundaries = np.flatnonzero(np.diff(regions[:, 0])) + 0.5
column_boundaries = np.flatnonzero(np.diff(regions[0])) + 0.5
region_centers = [np.argwhere(regions == region_id).mean(axis=0) for region_id in range(n_players)]
label_outline = withStroke(linewidth=2, foreground="#202020")
_, input_axes = plt.subplots(1, 4, figsize=(11, 3), layout="constrained")
for ax, (caption, selection) in zip(input_axes, selections.items(), strict=True):
    visible = np.isin(regions, selection)
    ax.imshow(np.where(visible[..., None], image, 170))
    for boundary in row_boundaries:
        ax.axhline(boundary, color="white", linewidth=0.8, alpha=0.8)
    for boundary in column_boundaries:
        ax.axvline(boundary, color="white", linewidth=0.8, alpha=0.8)
    for region_id, (row, column) in enumerate(region_centers):
        ax.text(
            column,
            row,
            str(region_id),
            ha="center",
            va="center",
            color="white" if region_id in selection else "#383838",
            fontsize=12,
            fontweight="bold",
            path_effects=[label_outline] if region_id in selection else [],
        )
    ax.set(title=caption)
    ax.set_axis_off()
plt.show()

# %%
# Explain Probability and Each Part of Uncertainty
# -------------------------------------------------
#
# The custom quantifier selects scalar outputs from the distributions that
# probly computes for the selected labels. The views of one :class:`~shapiq_games.ProblyGame`
# share a coalition cache. Each view retains its own empty-coalition value.
# :class:`~shapiq_benchmark.Benchmark` computes exact Shapley values (SV)
# and order-two k-SII for each label and quantity. A positive Shapley value
# means the region raises the chosen score on average across coalitions.

outputs = ("P", "TU", "AU", "EU")


def output_name(label: str, score: str) -> str:
    """Identify a scalar output independently of the visible regions."""
    return f"{label}.{score}"


def quantify_labels(sample: CategoricalDistributionSample) -> dict[str, np.ndarray]:
    """Quantify each binary label separately, keeping one row per coalition."""
    decomposition = decompose(sample, base=None)
    quantities = {
        "P": categorical_from_mean(sample).probabilities[..., 1],
        "TU": decomposition["total"],
        "AU": decomposition["aleatoric"],
        "EU": decomposition["epistemic"],
    }
    return {
        output_name(label, score): np.asarray(values)[:, index]
        for index, label in enumerate(labels)
        for score, values in quantities.items()
    }


def make_game(probabilities: np.ndarray) -> ProblyGame:
    """Replay the complete game from per-member presence probabilities."""

    def represent(coalitions: np.ndarray) -> CategoricalDistributionSample:
        """Look up coalition rows in the archived bit order."""
        rows = coalitions @ bit_weights
        return binary_sample(probabilities[:, rows])

    predictor = ProblyPredictor(
        represent, output=output_name(labels[0], "P"), quantifier=quantify_labels
    )
    return ProblyGame(n_players, predictor, normalize=False)


games = {method: make_game(probabilities) for method, probabilities in methods.items()}
explanations = {}
interactions = {}
selection_rows = [0, *(np.isin(range(n_players), ids) @ bit_weights for ids in selections.values())]
selection_names = ["Empty", *selections]
print("P is a probability. TU, AU and EU are in nats.")
print(f"{'Method':<12} {'Label':<8} {'Visible regions':<24} {'P':>8} {'TU':>8} {'AU':>8} {'EU':>8}")
for method, game in games.items():
    for label in labels:
        scores = {}
        for score in outputs:
            view = game.for_output(output_name(label, score))
            benchmark = Benchmark(view)
            scores[score] = view(coalitions)
            sv = benchmark.exact_values("SV", order=1)
            k_sii = benchmark.exact_values("k-SII", order=2)
            for result in (sv, k_sii):
                np.testing.assert_allclose(result.baseline_value, scores[score][0], atol=1e-10)
                total = sum(value for players, value in result.dict_values.items() if players)
                np.testing.assert_allclose(total, scores[score][-1] - scores[score][0], atol=1e-8)
            explanations[method, label, score] = sv
            interactions[method, label, score] = k_sii
        np.testing.assert_allclose(scores["AU"] + scores["EU"], scores["TU"], atol=1e-9)
        for caption, index in zip(selection_names, selection_rows, strict=True):
            row = " ".join(f"{scores[score][index]:>8.3g}" for score in outputs)
            print(f"{method:<12} {label:<8} {caption:<24} {row}")

# %%
# Where Do the Scores Change?
# ---------------------------
#
# The numbered image identifies the nine regions on every map. Each label
# has its own symmetric limits, shared across the two methods. AU, EU, and
# TU share a scale in nats within each label. The P maps use probability units.
# Use the colorbar of the relevant label and quantity to read the magnitude.
# The Shapley contributions average the effect of adding a region across
# coalitions and sum to the full-image score minus the empty-coalition score.
#
# The table reports probability and uncertainty for each specific visible
# input. A contribution averages the effect of a region across many inputs.
# Compare AU and EU for the same label to see which regions change individual
# uncertainty and which change disagreement.


def plot_region_reference(ax: Axes, label: str) -> None:
    """Show the image and the IDs used by every explanation of this label."""
    shapiq.region_attribution_plot(
        explanations["Ensemble", label, "P"],
        regions,
        ax=ax,
        image=image,
        show_region_ids=True,
        overlay_alpha=0.0,
        colorbar=False,
    )
    ax.set_title("Image regions")


for label in labels:
    figure = plt.figure(figsize=(11, 4.8), layout="constrained")
    figure.suptitle(f"{label} · regional Shapley values")
    grid = figure.add_gridspec(len(methods), len(outputs) + 1)
    plot_region_reference(figure.add_subplot(grid[:, 0]), label)
    for columns, scores, unit in (([1], ("P",), "Δp"), ([2, 3, 4], ("TU", "AU", "EU"), "nats")):
        limit = max(
            float(np.abs(explanations[method, label, score].get_n_order_values(1)).max())
            for method in methods
            for score in scores
        )
        axes = []
        for row, method in enumerate(methods):
            for column, score in zip(columns, scores, strict=True):
                ax = figure.add_subplot(grid[row, column])
                shapiq.region_attribution_plot(
                    explanations[method, label, score],
                    regions,
                    ax=ax,
                    colorbar=False,
                    max_score=max(limit, 1e-12),
                    show_region_ids=True,
                )
                ax.set_title(f"{method} · {score}")
                axes.append(ax)
        heatmap = axes[-1].images[0]
        figure.colorbar(
            heatmap,
            ax=axes,
            orientation="horizontal",
            label=f"Shapley contribution ({unit})",
            ticks=np.linspace(*heatmap.get_clim(), num=3),
            format="%.3g",
        )
    plt.show()

# %%
# Which Pairs Change Model Disagreement?
# --------------------------------------
#
# The matrices show signed order-two k-SII values for EU. Each entry
# summarizes the non-additive effect of a pair across coalitions. The two
# mirrored cells represent the same interaction, and gray marks the unused
# diagonal. The singleton and pair terms together sum to the full-image
# score minus the empty-coalition score, counting each pair once. The axes
# use the region numbers on the nearby image. Both methods share a scale
# within a label.

for label in labels:
    pair_figure, pair_axes = plt.subplots(1, 3, figsize=(10, 3.4), layout="constrained")
    pair_figure.suptitle(f"{label} · pair interactions for EU")
    plot_region_reference(pair_axes[0], label)
    limit = max(
        float(np.abs(interactions[method, label, "EU"].get_n_order_values(2)).max())
        for method in methods
    )
    matrix_axes = pair_axes[1:]
    for ax, method in zip(matrix_axes, methods, strict=True):
        shapiq.interaction_heatmap_plot(
            interactions[method, label, "EU"],
            ax=ax,
            max_score=max(limit, 1e-12),
            colorbar=False,
        )
        ax.set_title(method)
    pair_figure.colorbar(
        matrix_axes[-1].images[0],
        ax=matrix_axes.tolist(),
        label="EU interaction (nats)",
    )
    plt.show()

# %%
# Compare an Estimate to the Exact Explanation
# ---------------------------------------------
#
# For ensemble Guitar EU, the table reports mean squared error in nats squared
# against exact k-SII at three budgets for one random seed. The underlying
# game uses the same saved predictions at every budget, so this measures
# approximation error for that game.

benchmark_game = games["Ensemble"].for_output(output_name("Guitar", "EU"))
results = run(
    Benchmark(benchmark_game),
    [shapiq.KernelSHAPIQ],
    budgets=[64, 128, 512],
    index="k-SII",
    order=2,
    seeds=[0],
)
print(results[["budget", "mse"]].to_string(index=False))

# %%
# This example takes inspiration from the scene in `Figure 4 of the LIME
# paper <https://arxiv.org/html/1602.04938v3#S3.F4>`_. It uses a newly generated
# image and the archived model predictions. For a smaller runnable model
# and a comparison of masking strategies, see :ref:`probly-vit-example`.

# sphinx_gallery_thumbnail_number = 3
