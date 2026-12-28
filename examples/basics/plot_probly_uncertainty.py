"""
Same probability, different uncertainty
=======================================

Two points get the same mean probability of 50%. Do the models agree?
Use the optional ``probly`` extra to explain which features change model
disagreement, then compare how each model explains its own prediction.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from probly.representer import representer
from sklearn.datasets import make_moons
from sklearn.neighbors import KNeighborsClassifier

from shapiq import ExactComputer, get_explicit_subsets
from shapiq.plot import member_plot
from shapiq.probly import summarize_explanations
from shapiq_games.probly import ProblyGame, ProblyPredictor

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
for tag, xy, pos in zip("AB", points, [(8, 26), (21, -3)], strict=True):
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
# Turn disagreement into a game
# -----------------------------
# The players are x and y. A coalition switches the selected coordinates
# from A to B. In the next table, column x switches only x, giving
# (0.7, 0.15). Column y switches only y, giving (0.5, 0.0).
#
# The probly `representer
# <https://pwhofman.github.io/probly/latest/guide/core_pillars.html#pillar-2-representation>`_
# collects one class distribution per model. ``ProblyPredictor`` quantifies
# this sample. With ``game.for_output(...)``, we can use the mean probability
# of class 1 (P) or any of three uncertainty measures as the value of a
# shapiq game. Setting ``normalize=False`` preserves the value at A.


def coordinates(coalitions: np.ndarray) -> np.ndarray:
    """Replace only the selected coordinates of A with those of B."""
    point_a, point_b = points
    return np.where(coalitions, point_b, point_a)


predictor = ProblyPredictor(
    representer(models, sample_axis=0),
    preprocess=coordinates,
    class_index=1,
    member_ids=members,
)
game = ProblyGame(2, predictor, normalize=False)
masks = get_explicit_subsets(game.n_players, [0, 1, 2])
outputs = {"P": "probability", "TU": "total", "AU": "aleatoric", "EU": "epistemic"}
scores = {key: game.for_output(name)(masks) for key, name in outputs.items()}

print("       A     x     y     B")
for key, values in scores.items():
    print(f"{key:2}" + "".join(f"{value:6.3f}" for value in values))
np.testing.assert_allclose(scores["TU"], scores["AU"] + scores["EU"])
np.testing.assert_allclose(scores["P"][[0, -1]], probabilities.mean(axis=0))

# %%
# **Total uncertainty** (TU) is the entropy of the mean class distribution.
# It is the same at A and B. **Aleatoric uncertainty** (AU) averages the
# individual entropies and can reflect both data ambiguity and model limitations.
# **Epistemic uncertainty** (EU = TU - AU) measures disagreement here.
# All three measures are in nats. From A to B, EU rises by about 0.46 nats
# as AU falls by the same amount. The table shows rounded values.
#
# Does changing x matter more after changing y?
# ---------------------------------------------
# Apply ``ExactComputer`` to the EU game. We can change x first or last.
# The Shapley value of x averages the two changes in EU. Their difference
# (last minus first) is the pair interaction for this two-player game.

a, x_only, y_only, b = scores["EU"]
first, last = x_only - a, b - y_only
computer = ExactComputer(game.for_output("epistemic"))
sv = computer(index="SV", order=1)
pair = computer(index="k-SII", order=2)[(0, 1)]
print(f"x first    {first:+.4f} nats")
print(f"x last     {last:+.4f} nats")
print(f"Shapley x  {sv[(0,)]:+.4f} nats")
print(f"Shapley y  {sv[(1,)]:+.4f} nats")
print(f"Pair (x,y) {pair:+.4f} nats")
np.testing.assert_allclose(
    [sv[(0,)], pair, sv[(0,)] + sv[(1,)]],
    [(first + last) / 2, last - first, b - a],
)

# %%
# Changing x increases disagreement by about 0.03 nats on its own and by
# 0.43 nats after changing y. The interaction of 0.40 nats captures this
# difference. The two Shapley values already sum to the change in EU, so
# adding the interaction would double count part of it.
#
# Do the models credit the same features?
# ---------------------------------------
# Now explain the **probability of class 1** separately for each model.
# Passing ``member`` keeps its identity fixed across all four coalitions.
# ``summarize_explanations`` compares the resulting Shapley values feature by feature.

explanations = {}
for name, predictions in zip(members, probabilities, strict=True):
    member_game = game.for_output("probability", member=name)
    np.testing.assert_allclose(member_game(masks[[0, -1]]), predictions)
    explanations[name] = ExactComputer(member_game)(index="SV", order=1)

summary = summarize_explanations(explanations)
fig, ax = plt.subplots(figsize=(5.4, 3.1), layout="constrained")
member_plot(summary, feature_names=["x", "y"], ax=ax)
for name, dots in zip(members, ax.collections[:-1], strict=True):
    offsets = dots.get_offsets()
    member_sv = explanations[name]
    np.testing.assert_allclose(offsets[:, 0], [member_sv[(0,)], member_sv[(1,)]])
    for xy in offsets:
        ax.annotate(name, xy, xytext=(6, 0), textcoords="offset points", va="center")
ax.margins(x=0.11)
ax.set_title("Mean contributions cancel, but the models differ")
ax.set_xlabel("Shapley contribution to P(class 1) from A to B")
plt.show()

# %%
# The mean contributions (diamonds) cancel. They are -0.125 for x and +0.125
# for y. Yet for y, M1 contributes +0.5 (pink), M2 zero (grey) and M3 -0.125
# (blue). A zero can hide opposing effects. For M1, switching x first changes
# the probability by -0.25 and switching it last by +0.25.
#
# Vertical spacing separates the dots. Each row's SD is the population
# standard deviation of the three contributions. It measures variation in
# explanations, distinct from EU or estimation error.
#
# See :ref:`games-probly` for supported outputs. To try an interactive
# example, visit :ref:`demos/probly/index:Can Models Agree and Still Be Wrong?`

# %%
# Optional: Which neighbours voted?
# ---------------------------------
# To check the six predictions above, look up each model's four nearest
# training points. The indices returned by each classifier refer to its
# own training subset, so we map them back to the full dataset.

fig, axes = plt.subplots(
    2, len(models), figsize=(6, 3.9), sharex=True, sharey=True, layout="constrained"
)
fig.suptitle("Votes for class 1 among the four nearest neighbours")
for col, (model, rows) in enumerate(zip(models, groups, strict=True)):
    neighbours = rows[model.kneighbors(points, return_distance=False)]
    votes = labels[neighbours]
    np.testing.assert_allclose(votes.mean(axis=1), probabilities[col])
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
