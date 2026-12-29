"""
Same probability, different uncertainty
=======================================

Two points get the same mean probability of 50%. Do the models agree?
Use the optional ``probly`` extra to explain which features change model
disagreement and when the two coordinates reinforce each other.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from probly.representer import representer
from sklearn.datasets import make_moons
from sklearn.neighbors import KNeighborsClassifier

from shapiq import ExactComputer, get_explicit_subsets, summarize_explanations
from shapiq.plot import member_plot
from shapiq_games import TabularLocalExplanation
from shapiq_games.probly import ProblyPredictor

# %%
# Two points with the same average
# --------------------------------
# The synthetic `two moons dataset <https://scikit-learn.org/stable/modules/generated/sklearn.datasets.make_moons.html>`_
# has two classes shaped like interleaving half circles. Noise makes them overlap.
# We chose A and B on a grid to illustrate two ways to average 50%.
# Black crosses mark these queries among the 240 training points.

X, labels = make_moons(n_samples=240, noise=0.3, random_state=1)
points = np.array([[0.5, 0.15], [0.7, 0.0]])

styles = [(0, "#1e88e5", "o"), (1, "#ff0d57", "^")]
fig, ax = plt.subplots(figsize=(5.4, 3.8), layout="constrained")
for label, colour, marker in styles:
    cloud = X[labels == label]
    ax.plot(*cloud.T, marker, color=colour, ms=4, alpha=0.65, label=f"Class {label}")
ax.plot(*points.T, "kX", ms=8, mec="white")
line = {"arrowstyle": "-", "shrinkB": 4}
for tag, xy, pos in zip("AB", points, [(8, 26), (-17, -13)], strict=True):
    ax.annotate(tag, xy, pos, textcoords="offset points", weight="bold", arrowprops=line)
ax.set(xlabel="x", ylabel="y", aspect="equal", title="Two points in the overlap")
ax.legend(loc="upper right", frameon=False)
plt.show()

# %%
# We train three classifiers on disjoint sets of 80 points each. Each model
# estimates the probability of class 1 by the fraction of its four nearest
# neighbours in that class. These estimates are uncalibrated.

members = ("M1", "M2", "M3")
groups = np.split(np.arange(len(X)), len(members))
models = [KNeighborsClassifier(n_neighbors=4).fit(X[ids], labels[ids]) for ids in groups]
probabilities = np.stack([model.predict_proba(points)[:, 1] for model in models])

print(" ", *(f"{name:>4}" for name in members), "Mean")
for tag, row in zip("AB", probabilities.T, strict=True):
    print(tag, *(f"{p:4.0%}" for p in row), f"{row.mean():4.0%}")

# %%
# At A, all three models predict 50%. At B, two models give opposite answers.
# The mean is still 50%. How much does each coordinate contribute to the change
# in disagreement? The optional final section shows which neighbours voted.
#
# Choose what to explain
# ----------------------
# The probly `representer
# <https://pwhofman.github.io/probly/latest/guide/core_pillars.html#pillar-2-representation>`_
# keeps one distribution per model. The first axis indexes the three models.
# Class columns must agree across models. Here each model orders its classes
# as 0, 1, so ``class_index=1`` selects the probability of class 1.
# Calling ``ProblyPredictor`` returns the selected measure for each input.
# We choose **epistemic uncertainty** (EU) for the game and use
# ``evaluate_outputs`` to compare all four measures at A and B.

predictor = ProblyPredictor(representer(models, sample_axis=0), output="epistemic", class_index=1)
scores = predictor.evaluate_outputs(points)
print("                   A       B")
for name, (at_a, at_b) in scores.items():
    print(f"{name:<13}{at_a:8.3f}{at_b:8.3f}")

# %%
# All three entropy measures use both classes and are in nats.
# **Total uncertainty** (TU) is the entropy of the mean
# distribution. **Aleatoric uncertainty** (AU) averages the individual
# entropies, which can reflect ambiguous inputs or model limitations.
# EU = TU - AU measures disagreement here. From A to B, TU stays the same
# while EU rises by about 0.46 nats and AU falls by the same amount.
#
# Turn disagreement into a game
# -----------------------------
# Explain B relative to A with shapiq's baseline imputer. The players are x
# and y. Each coalition takes its selected coordinates from B and the rest
# from A. For example, selecting x alone gives (0.7, 0.15). The predictor
# receives coordinates and returns only EU. With ``normalize=False`` the empty
# coalition keeps its actual value at A.

game = TabularLocalExplanation(
    predictor, data=X, x=points[1], imputer="baseline", baseline=points[0], normalize=False
)
masks = get_explicit_subsets(game.n_players, [0, 1, 2])
a, x_only, y_only, b = game(masks)
print(f"EU (nats)   A {a:.3f}   x only {x_only:.3f}   y only {y_only:.3f}   B {b:.3f}")

# %%
# Does changing x matter more after changing y?
# ---------------------------------------------
# Apply ``ExactComputer`` to the EU game. We can change x first or last.
# The Shapley value of x averages the two changes in EU. Their difference
# (last minus first) is the pair interaction for this two-player game.

first, last = x_only - a, b - y_only
computer = ExactComputer(game)
sv = computer(index="SV", order=1)
pair = computer(index="k-SII", order=2)[(0, 1)]
print(f"x first    {first:+.4f} nats")
print(f"x last     {last:+.4f} nats")
print(f"Shapley x  {sv[(0,)]:+.4f} nats")
print(f"Shapley y  {sv[(1,)]:+.4f} nats")
print(f"Pair (x,y) {pair:+.4f} nats")

# %%
# Changing x increases disagreement by about 0.03 nats on its own and by
# 0.43 nats after changing y. The interaction of 0.40 nats captures this
# difference. The two Shapley values already sum to the change in EU, so
# adding the interaction would double count part of it.
#
# This comparison depends on the reference and the imputer. It describes
# these models' predictions and does not establish a causal effect.
# With ``output="aleatoric"`` the same game would explain the drop in AU.
#
# Do the models credit the same features?
# ---------------------------------------
# Switch the question. Explain each model's **probability of class 1**
# relative to the same A. We can pass the fitted classifiers to shapiq
# directly, since each one already provides that probability.

explanations = {}
for name, model in zip(members, models, strict=True):
    member_game = TabularLocalExplanation(
        model,
        data=X,
        x=points[1],
        class_index=1,
        imputer="baseline",
        baseline=points[0],
        normalize=False,
    )
    explanations[name] = ExactComputer(member_game)(index="SV", order=1)

summary = summarize_explanations(explanations)
member_plot(summary, feature_names=["x", "y"], show=False)
plt.xlabel("Shapley contribution to P(class 1) from A to B")
plt.show()

# %%
# Read the **horizontal** positions. For y, M1 contributes +0.5 (pink),
# M2 zero (grey) and M3 -0.125 (blue). The vertical offsets separate the
# models. The signed means (diamonds) are -0.125 for x and +0.125 for y.
# They cancel, consistent with the unchanged mean probability.
#
# SD is the population standard deviation of these three contributions.
# This describes variation across explanations. In the first game, we
# instead explained the disagreement itself, measured in nats.

# %%
# Optional: Which neighbours voted?
# ---------------------------------
# To check the six predictions above, look up each model's four nearest
# training points. The indices returned by each classifier refer to its
# own training subset, so we map them back to the full dataset.

fig, axes = plt.subplots(
    2, len(models), figsize=(6, 3.9), sharex=True, sharey=True, layout="constrained"
)
fig.suptitle("Class 1 votes among four neighbours")
for col, (model, rows) in enumerate(zip(models, groups, strict=True)):
    neighbours = rows[model.kneighbors(points, return_distance=False)]
    votes = labels[neighbours]
    shared = np.intersect1d(*neighbours)
    axes[0, col].set_title(members[col], weight="bold")
    for row, (query, ids) in enumerate(zip(points, neighbours, strict=True)):
        ax = axes[row, col]
        ax.set(aspect="equal", xticks=[], yticks=[])
        for neighbour in X[ids]:
            ax.plot(*np.stack([query, neighbour]).T, c="0.5", linewidth=1, zorder=0)
        for label, colour, marker in styles:
            near = X[ids[labels[ids] == label]]
            ax.scatter(*near.T, c=colour, marker=marker, s=30, ec="white", lw=0.5)
        ax.scatter(*X[shared].T, s=82, facecolors="none", ec="black", lw=0.9)
        ax.scatter(*query, marker="X", c="black", s=38)
        offset = (0, 10) if row == 0 else (-17, -4)
        ax.annotate("AB"[row], query, offset, textcoords="offset points", weight="bold")
        vote = votes[row]
        score = f"{vote.sum()}/{vote.size} = {vote.mean():.0%}"
        ax.text(0.05, 0.06, score, transform=ax.transAxes, fontsize=11)
plt.show()

# %%
# All panels use the same scale. In each column, lines connect A or B
# (black crosses) to its four neighbours. The ring marks the training point
# shared by both neighbourhoods. At A, every model counts two triangles
# (class 1). At B, M1 counts four, M2 two and M3 none.
