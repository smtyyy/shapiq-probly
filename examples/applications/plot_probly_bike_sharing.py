"""
Can trees agree more as prediction error grows?
===============================================

At 8 am on two successive days, a forest predicts more rentals on the
second day. Do the trees disagree more, too? With the optional ``probly``
extra we can explain both the predicted count and the spread across trees.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
from probly.representer import representer
from sklearn.ensemble import RandomForestRegressor

from shapiq import ExactComputer
from shapiq.plot import waterfall_plot
from shapiq_games import TabularLocalExplanation
from shapiq_games.probly import ProblyPredictor

# %%
# Compare two mornings at the same hour
# -------------------------------------
# Use shapiq's copy of the hourly
# `Bike Sharing dataset <https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset>`_
# (H. Fanaee-T, CC BY 4.0, OpenML 42713). Fit only on 2011. Compare
# the first working day at 8 am in 2012 with the preceding non-working day
# at 8 am. Temperature is in degrees Celsius and humidity is a fraction.

records = pd.read_csv(
    "https://raw.githubusercontent.com/mmschlk/shapiq/"
    "336096d78e24005ef759f2cb7d618b6f9ca33baa/data/bike.csv"
)
names = ["hour", "workingday", "temp", "humidity"]
train = records[records.year == 2011]
background = train[names].to_numpy(dtype=float)
forest = RandomForestRegressor(n_estimators=50, min_samples_leaf=5, random_state=42)
forest.fit(background, train["count"])

mornings = records[(records.year == 2012) & (records.hour == 8)]
first_workday = mornings[mornings.workingday == 1].index[0]
comparison = mornings.loc[:first_workday].tail(2)
print(comparison[[*names, "count"]].to_string(index=False))
rows = comparison[names].to_numpy(dtype=float)
reference, point = rows

# %%
# One sample, two questions
# --------------------------
# The probly representer collects one numeric prediction per fitted tree.
# Pass named measures to ``ProblyPredictor`` as a custom quantifier.
# The mean is the forest prediction. The population standard deviation
# describes the spread of these 50 trees in the same units, rentals per hour.
# The trees share training data. Their spread is not a prediction interval.

trees = representer(forest.estimators_, sample_axis=0)
measures = {
    "mean": lambda sample: sample.sample_mean(),
    "spread": lambda sample: sample.sample_std(ddof=0),
}
mean = ProblyPredictor(trees, quantifier=measures, output="mean")
spread = ProblyPredictor(trees, quantifier=measures, output="spread")
scores = mean.evaluate_outputs(rows)
for name, (start, end) in scores.items():
    print(f"{name:6}  {start:.2f} → {end:.2f} rentals per hour")

# %%
# Which features drive the predicted change?
# -------------------------------------------
# Use the same game for each question, changing only the scalar prediction.
# Absent features come from the reference morning. The 16 coalitions mix
# features from both days, so some combinations may be unusual. The results
# describe this comparison and do not measure causal effects.
#
# Each waterfall starts at the reference value (labelled E[f(X)]) and ends
# at the value on the working day. Read from bottom to top. Pink adds to
# the prediction and blue subtracts from it. The first plot explains the mean.


def explain(predictor: ProblyPredictor) -> None:
    """Explain one scalar response relative to the same observed morning."""
    game = TabularLocalExplanation(
        predictor, data=background, x=point, imputer="baseline", baseline=reference, normalize=False
    )
    values = ExactComputer(game)(index="SV", order=1)
    fig = plt.figure()
    fig.subplots_adjust(left=0.2, right=0.87, top=0.83, bottom=0.16)
    waterfall_plot(
        values,
        feature_names=["Hour", "Working day", "Temperature", "Humidity"],
        abbreviate=False,
        show=False,
    )
    fig.suptitle(f"Tree {predictor.output} (rentals per hour)")
    plt.show()


explain(mean)

# %%
# Which features change the spread?
# ----------------------------------
# A positive contribution now increases the standard deviation of the tree
# predictions. Compare the labelled values across plots, as each waterfall
# has its own horizontal scale.

explain(spread)


# %%
# The fixed hour contributes zero. The change to a working day adds about
# 202 rentals per hour to the mean and 7 to the spread. Lower temperature
# and higher humidity together reduce the spread by about 22. The trees
# agree more on the second morning, yet the forest predicts about 203
# rentals when 354 were observed. The absolute error grows from about
# 1 to 151 rentals per hour. Tree spread alone cannot tell us this.
