"""Explain predictive uncertainty with probly
==========================================

Which parts of a handwritten digit support the prediction of a 6, and which make
two classifiers disagree? This offline example trains two small classifiers,
explains their predicted probability and uncertainty over four image regions,
and shows where the explanations differ. It needs the optional ``shapiq[probly]``
extra.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from probly.representer import representer
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

import shapiq
from shapiq.probly import ExplanationSummary, member_plot, summarize_explanations
from shapiq_games.probly import ImageProblyGame, ProblyPredictor
from shapiq_games.vision import grid_regions

# %%
# .. _probly-image-example:
#
# Explaining a Handwritten Digit
# ------------------------------
#
# We fit two logistic regression classifiers on separate halves of the training
# data. For this illustration, we picked one held-out image on which their most
# likely digits differ.
#
# Data: Alpaydin and Kaynak (1998), `Optical Recognition of Handwritten Digits
# <https://doi.org/10.24432/C50P49>`_, UCI Machine Learning Repository,
# `CC BY 4.0 <https://creativecommons.org/licenses/by/4.0/>`_.
# We use the 8-by-8 grayscale images bundled with scikit-learn and copy the grayscale
# channel to RGB. We display the digit as dark strokes on a light background.
# For the model, absent regions are set to zero, the value of a blank pixel.

digits = load_digits()
train, held_out = train_test_split(
    np.arange(len(digits.target)), test_size=0.2, random_state=0, stratify=digits.target
)
training_halves = train_test_split(
    train, test_size=0.5, random_state=0, stratify=digits.target[train]
)
models = [
    LogisticRegression(max_iter=500).fit(digits.data[indices] / 16.0, digits.target[indices])
    for indices in training_halves
]

example_index = held_out[241]
target = int(digits.target[example_index])
image = np.repeat(digits.images[example_index, ..., None], 3, axis=-1).astype(np.uint8)
regions = grid_regions(*image.shape[:2], rows=2, cols=2)


def digit_features(images: np.ndarray) -> np.ndarray:
    """Flatten the first channel of each masked image and scale it to [0, 1]."""
    return images[..., 0].reshape(len(images), -1) / 16.0


print(f"Recorded digit: {target}")
for number, model in enumerate(models, start=1):
    probabilities = model.predict_proba(digit_features(image[None]))[0]
    top_class = probabilities.argmax()
    print(f"Model {number} favors {model.classes_[top_class]} ({probabilities[top_class]:.1%})")

# %%
# Choose What to Explain
# ----------------------
#
# Each model returns probabilities for the same ten digits, ordered from 0 to 9.
# probly's ``representer`` selects an ``IterableSampler`` for the list of models.
# For each masked image, the sampler collects one categorical distribution per
# model. ``sample_axis=0`` stacks those distributions along the first axis.
# The :class:`~shapiq_games.ProblyPredictor` turns that sample into scalar outputs.
# The probability output takes the mean probability of the fixed target digit,
# 6, for every mask. Total uncertainty is the entropy of the mean prediction.
# Aleatoric uncertainty is the mean of the two entropies, and the difference is
# epistemic uncertainty, which measures disagreement between these two models.


ensemble_representer = representer(models, sample_axis=0)
member_ids = ("Model 1", "Model 2")
predictor = ProblyPredictor(
    ensemble_representer, preprocess=digit_features, class_index=target, member_ids=member_ids
)
game = ImageProblyGame(image, predictor, regions=regions, fill="black", normalize=False)
views = {name: game.for_output(name) for name in ("probability", "total", "aleatoric", "epistemic")}

# The first coalition shows no quadrants, and the last shows all four.
coalitions = shapiq.get_explicit_subsets(game.n_players, list(range(game.n_players + 1)))
scores = {name: view(coalitions) for name, view in views.items()}
np.testing.assert_allclose(scores["total"], scores["aleatoric"] + scores["epistemic"])

print(f"{'Output':<24} {'Blank image':>12} {'Full image':>12}")
for name, values in scores.items():
    label = f"P({target})" if name == "probability" else f"{name.title()} (nats)"
    print(f"{label:<24} {values[0]:>12.3f} {values[-1]:>12.3f}")

# %%
# The full image reduces total uncertainty, even as the classifiers disagree
# more. The decrease in their mean entropy is larger than the increase in
# disagreement.
#
# The probabilities refer to the recorded digit 6 throughout. All three
# uncertainty measures use the entire distribution over ten digits.
#
# What Changes When We Reveal One Quadrant?
# -----------------------------------------
#
# Start with the left half, then reveal the top right (region 1). The difference
# between these two predictions is local to this particular choice of the other
# regions. The Shapley value averages such changes across all contexts, with
# weights determined by the order in which the four regions are revealed.
# We compute the exact Shapley values once. Setting the overlay opacity to
# zero first shows only the masked image and numbered boundaries.

computers = {name: shapiq.ExactComputer(view) for name, view in views.items()}
shapley = {name: computer(index="SV", order=1) for name, computer in computers.items()}

selections = np.array(
    [
        [0, 0, 0, 0],
        [1, 0, 1, 0],
        [1, 1, 1, 0],
        [1, 1, 1, 1],
    ],
    dtype=bool,
)
probabilities = views["probability"](selections)
fig, axes = plt.subplots(1, 4, figsize=(9, 2.9), layout="constrained")
for ax, mask, probability in zip(axes, selections, probabilities, strict=True):
    shapiq.region_attribution_plot(
        shapley["probability"],
        regions,
        image=1 - game.masked_image(mask) / 16.0,
        overlay_alpha=0,
        show_region_ids=True,
        colorbar=False,
        ax=ax,
    )
    visible = ", ".join(map(str, np.flatnonzero(mask))) or "none"
    ax.set(title=f"Visible: {visible}\nP({target}) = {probability:.1%}")
plt.show()
print(
    f"Adding region 1 to 0 and 2 changes P({target}) by "
    f"{100 * (probabilities[2] - probabilities[1]):+.1f} percentage points."
)

# %%
# Explain Regions and Their Interactions
# --------------------------------------
#
# :class:`~shapiq.game_theory.ExactComputer` can explain any of the four views.
# Choose each score in turn. The three entropy maps share a scale in nats.
# The matrix uses its own scale for signed interaction values.

epistemic_pairs = computers["epistemic"](index="k-SII", order=2)

fig, axes = plt.subplots(2, 3, figsize=(10, 6), layout="constrained")
original, probability_ax, pairs_ax = axes[0]

shapiq.region_attribution_plot(
    shapley["probability"],
    regions,
    image=1 - image / 16.0,
    overlay_alpha=0,
    show_region_ids=True,
    colorbar=False,
    ax=original,
)
original.set_title(f"Handwritten {target}")

shapiq.region_attribution_plot(
    shapley["probability"],
    regions,
    ax=probability_ax,
    show_region_ids=True,
    colorbar_label="Shapley contribution (Δp)",
)
probability_ax.set_title(f"Probability of {target}")
measures = ("total", "aleatoric", "epistemic")
limit = max(float(np.max(np.abs(shapley[name].get_n_order_values(1)))) for name in measures)
for name, ax in zip(measures, axes[1], strict=True):
    shapiq.region_attribution_plot(
        shapley[name], regions, ax=ax, show_region_ids=True, max_score=limit, colorbar=False
    )
    ax.set_title(f"{name.title()} uncertainty")
fig.colorbar(
    axes[1, 0].images[0],
    ax=list(axes[1]),
    label="Shapley contribution (nats)",
    orientation="horizontal",
    shrink=0.8,
)
shapiq.interaction_heatmap_plot(
    epistemic_pairs, ax=pairs_ax, colorbar_label="Pairwise k-SII (nats)"
)
pairs_ax.set(title="Epistemic interactions", xlabel="Region")
plt.show()

# %%
# The upper right quadrant (region 1) lowers the probability of a 6 but raises
# disagreement on average. The lower left (region 2) raises both. Their positive
# interaction indicates that revealing them together raises disagreement more
# than their separate effects would suggest, averaged over the other regions.
# These effects are relative to replacing missing regions with blank pixels.
# The gray diagonal has no pairwise values. Read the values on the lower row
# using its shared scale. The contributions to AU and EU add to the one for TU.
#
# Do the Models Rely on the Same Evidence?
# ----------------------------------------
#
# The epistemic map explains a change in disagreement. To see whether the
# explanations themselves differ, keep each model fixed over all 16 inputs.
# Explain its probability of a 6 and its own entropy separately. The following
# two calls select views of the same game, with different baselines.

model_one = game.for_output("probability", member="Model 1")
model_two = game.for_output("probability", member="Model 2")
print(
    f"Full image P({target}): {model_one.original_model_output:.1%} and {model_two.original_model_output:.1%}"
)


def explain_members(measure: str) -> tuple[ExplanationSummary, ExplanationSummary]:
    """Summarize Shapley values and order-two interactions across the two models."""
    computers = {
        member: shapiq.ExactComputer(game.for_output(measure, member=member))
        for member in member_ids
    }
    singles = {name: computer(index="SV", order=1) for name, computer in computers.items()}
    pairs = {name: computer(index="k-SII", order=2) for name, computer in computers.items()}
    # Complete exact k-SII games can omit coefficients equal to zero.
    return summarize_explanations(singles), summarize_explanations(pairs, implicit_zeros=True)


probability_terms = explain_members("probability")
entropy_terms = explain_members("entropy")

# %%
# With equal weights the mean Shapley value for probability is the Shapley
# value of the mean probability. The same linearity links individual entropy
# contributions to the explanation of aleatoric uncertainty (AU). Entropy
# of the mean prediction (TU) is a different quantity.

for summaries, output in ((probability_terms, "probability"), (entropy_terms, "aleatoric")):
    computer = computers[output]
    for summary, index, order in zip(summaries, ("SV", "k-SII"), (1, 2), strict=True):
        reference = computer(index=index, order=order)
        np.testing.assert_allclose(summary.mean.baseline_value, reference.baseline_value)
        for term, value in summary.mean.dict_values.items():
            np.testing.assert_allclose(value, reference[term], atol=1e-12)

# %%
# Read the horizontal distance between the two markers on each row.
# Shape identifies the model. Color indicates the sign. A wide gap means
# that the two models assign different contributions. Points on opposite
# sides of zero indicate opposite directions. A pair is shown once.
# The same horizontal scale applies down each column.

fig, axes = plt.subplots(2, 2, figsize=(9, 6), sharex="col", layout="constrained")
for column, summaries in enumerate((probability_terms, entropy_terms)):
    for order, summary in enumerate(summaries, start=1):
        ax = axes[order - 1, column]
        terms = sorted(term for term in summary.mean.dict_values if len(term) == order)
        member_plot(summary, terms=terms, ax=ax, show_mean=False, show_std=False)
        ax.set_ylabel("Region (SV)" if order == 1 else "Pair (k-SII)")
axes[0, 0].set_title(f"Probability of {target}")
axes[0, 1].set_title("Individual entropy")
axes[1, 0].set_xlabel("Contribution (Δp)")
axes[1, 1].set_xlabel("Contribution (nats)")
markers = [Line2D([], [], linestyle="none", marker=shape, color="0.2") for shape in ("o", "x")]
fig.legend(markers, member_ids, loc="outside upper center", ncols=2)
plt.show()

# %%
# In the lower left quadrant (region 2), both models give the digit 6 more
# probability on average. Yet the first model becomes less certain across all
# ten classes and the second becomes more certain. The pair (0, 2) also has
# opposite signs for individual entropy. A mean map can hide these differences.
#
# The standard deviation describes these two models. It is not a confidence
# interval. For two equally weighted observations it is half the distance
# between the points. Region 1 and pair (1, 2) illustrate the two orders.

for summary, term in zip(probability_terms, ((1,), (1, 2)), strict=True):
    print(
        f"{term}: mean {summary.mean[term]:+.3f}, standard deviation {summary.std[term]:.3f} (Δp)"
    )

# %%
# See :ref:`games-probly` for alternative inputs and CPU MC dropout.
# Use the same member identity across all coalitions. A new random draw for
# each quadrant selection would mix different models into the same explanation.

# sphinx_gallery_thumbnail_number = 2
