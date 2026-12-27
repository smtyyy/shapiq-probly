"""
Same probability, different uncertainty
========================================

Three classifiers assign a point to one of two moons. Can we tell whether they
all hesitate or confidently disagree? We use the optional ``probly`` extra to turn
each measure into a game and explain it with :class:`~shapiq.ExactComputer`.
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
# Train on three disjoint subsets. Each model estimates the probability of
# class 1 by the fraction of its four nearest neighbours in that class.
# We picked A and B on a grid to illustrate two different ways to average 50%.

X, y = make_moons(n_samples=240, noise=0.3, random_state=1)
groups = np.split(np.arange(len(y)), 3)
models = [KNeighborsClassifier(n_neighbors=4).fit(X[rows], y[rows]) for rows in groups]
reference = np.array([0.5, 0.15])
point = np.array([0.7, 0.0])
points = np.stack([reference, point])
votes = np.stack([model.predict_proba(points)[:, 1] for model in models])
print("Rows are classifiers, columns are A and B")
print(votes)

fig, axes = plt.subplots(1, 3, figsize=(8, 3.2), layout="constrained", sharex=True, sharey=True)
for i, (ax, model, rows) in enumerate(zip(axes, models, groups, strict=True)):
    neighbours = model.kneighbors(points, return_distance=False)
    for label, colour, marker in [(0, "#1e88e5", "o"), (1, "#ff0d57", "^")]:
        group = rows[y[rows] == label]
        ax.scatter(
            *X[group].T, color=colour, marker=marker, s=22, alpha=0.55, label=f"Class {label}"
        )
    near = X[rows[np.unique(neighbours)]]
    ax.scatter(*near.T, s=80, facecolors="none", edgecolors="#303030", linewidth=1)
    for name, xy, offset in zip("AB", points, [(-42, 34), (31, -42)], strict=True):
        ax.annotate(
            name,
            xy,
            xytext=offset,
            textcoords="offset points",
            weight="bold",
            arrowprops={"arrowstyle": "->"},
            bbox={"fc": "white", "ec": "none"},
        )
    ax.set_title(f"Model {i + 1}\nA {votes[i, 0]:.0%}  ·  B {votes[i, 1]:.0%}")
    ax.set_xlabel("x")
    ax.set_aspect("equal")
axes[0].set_ylabel("y")
axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.3), ncols=2, frameon=False)
plt.show()

# %%
# Rings mark neighbours of A or B. At A, each vote is split two against two.
# At B, models 1 and 3 vote unanimously in opposite directions and model 2
# still splits its vote. These frequencies have not been calibrated.
#
# From coordinates to uncertainty
# --------------------------------
# A coalition switches selected coordinates from A to B. The probly
# `representer <https://pwhofman.github.io/probly/latest/getting_started.html>`_
# collects the three class distributions. :class:`~shapiq_games.probly.ProblyPredictor`
# quantifies the sample. Each game view reads one number per coalition.
# Keeping the empty value lets us read the actual probability and entropies.


def coordinates(coalitions: np.ndarray) -> np.ndarray:
    """Replace only the selected coordinates of A with those of B."""
    return np.where(coalitions, point, reference)


members = ("Model 1", "Model 2", "Model 3")
predictor = ProblyPredictor(
    representer(models, sample_axis=0), preprocess=coordinates, class_index=1, member_ids=members
)
game = ProblyGame(2, predictor, normalize=False)
masks = get_explicit_subsets(game.n_players, [0, 1, 2])
scores = {
    name: game.for_output(name)(masks)
    for name in ("probability", "total", "aleatoric", "epistemic")
}
print("                    A    x only    y only         B")
for name, values in scores.items():
    print(f"{name:12}" + "".join(f"{value:10.4f}" for value in values))
np.testing.assert_allclose(scores["total"], scores["aleatoric"] + scores["epistemic"])
np.testing.assert_allclose(scores["probability"][[0, -1]], votes.mean(axis=0))

# %%
# **Total uncertainty** is the entropy of the mean distribution, equal at A and B.
# **Aleatoric uncertainty** (AU) averages the three entropies. The difference
# **epistemic uncertainty** (EU) measures disagreement among these models.
# All three are in nats. AU can reflect model limitations as well as ambiguity in the data.
# At A, all three models give class 1 a probability of 50%, so EU is zero.
# At B, two models give opposite answers. EU rises to about 0.46 nats even
# though the mean probability has returned to 50%.
#
# Does changing x matter more after changing y?
# ----------------------------------------------
# Explain EU. In one order we change x first, in the other we change it last.
# The Shapley value averages those two changes. Their difference is the pair
# interaction for this two-player game.

a, x_only, y_only, b = scores["epistemic"]
first, last = x_only - a, b - y_only
computer = ExactComputer(game.for_output("epistemic"))
sv = computer(index="SV", order=1)
pair = computer(index="k-SII", order=2)[(0, 1)]
print(f"Change x first {first:+.4f}, last {last:+.4f} nats")
print(f"Shapley values for x and y {sv[(0,)]:+.4f}, {sv[(1,)]:+.4f} nats")
print(f"Pair interaction {pair:+.4f} nats")
np.testing.assert_allclose(
    [sv[(0,)], pair, sv[(0,)] + sv[(1,)]], [(first + last) / 2, last - first, b - a]
)

# %%
# The pair is an additional description of how context matters. Adding it to
# the Shapley values would double count part of the change. Here changing x
# increases disagreement by about 0.03 nats on its own, but by 0.43 nats
# after changing y. Their difference of 0.40 nats explains why the two
# coordinates matter especially in combination.
#
# Do the models explain their predictions in the same way?
# ---------------------------------------------------------
# Switch to the class-1 probability. Track the same model across all four
# coalitions. The population standard deviation here describes three explanations.
# It is distinct from EU and from numerical approximation error.

explanations = {
    name: ExactComputer(game.for_output("probability", member=name))(index="SV", order=1)
    for name in members
}
summary = summarize_explanations(explanations)
fig, ax = plt.subplots(figsize=(7, 2.6), layout="constrained")
member_plot(summary, feature_names=["x", "y"], ax=ax)
ax.set_xlabel("Shapley contribution to class-1 probability (Δp)")
plt.show()

# %%
# Although the mean probability returns to 50%, the first model moves up by
# 0.5 and the third moves down by 0.5. The diamond is the mean contribution
# per coordinate. Within each row, the dots from top to bottom follow
# the order of the models. See :ref:`games-probly` for the supported outputs and
# :doc:`the interactive colour experiment </demos/probly/index>` for another
# case where averaging hides opposing changes.
