"""
Why do the trees disagree about bike rentals?
=============================================

An eight o'clock commute may increase both the predicted number of rentals
and the spread across trees. Which inputs matter for each? We use the optional
``probly`` extra with the standard :class:`~shapiq_games.TabularLocalExplanation`
game. No classification or entropy is needed.
"""

from __future__ import annotations

import numpy as np
from probly.representer import representer
from sklearn.datasets import fetch_openml
from sklearn.ensemble import RandomForestRegressor

from shapiq import ExactComputer
from shapiq.plot import waterfall_plot
from shapiq_games import TabularLocalExplanation
from shapiq_games.probly import ProblyPredictor

# %%
# Predict the first working morning of 2012
# ------------------------------------------
# Use the raw hourly records from
# `Bike Sharing <https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset>`_
# (H. Fanaee-T, CC BY 4.0, via OpenML 42713). This keeps the original units
# and avoids fitting any transformations on future data. Only 2011 enters the fit.
# Temperature is in degrees Celsius and humidity is a fraction.

records = fetch_openml(data_id=42713, as_frame=True).frame
names = ["hour", "workingday", "temp", "humidity"]
train = records[records.year.astype(int) == 2011]
test = records[records.year.astype(int) == 2012]
background = train[names].to_numpy(dtype=float)
forest = RandomForestRegressor(n_estimators=50, min_samples_leaf=5, random_state=42)
forest.fit(background, train["count"])
morning = test[(test.hour.astype(int) == 8) & (test.workingday.astype(int) == 1)].iloc[0]
point = morning[names].to_numpy(dtype=float)
reference = background[0]
print(names)
print("First hour of 2011", reference)
print("Working morning", point)
print("Observed rentals", morning["count"])

# %%
# One sample, two questions
# --------------------------
# The probly representer collects one prediction per fitted tree. We select
# its sample mean or population standard deviation as the scalar prediction.
# Both have units of rentals per hour. The trees share training data. Their
# spread describes this forest and does not give a calibrated prediction interval.

trees = representer(forest.estimators_, sample_axis=0)
measures = {
    "mean": lambda sample: sample.sample_mean(),
    "spread": lambda sample: sample.sample_std(ddof=0),
}
mean = ProblyPredictor(trees, quantifier=measures, output="mean")
spread = ProblyPredictor(trees, quantifier=measures, output="spread")
rows = np.stack([reference, point])
scores = mean.evaluate_outputs(rows)
np.testing.assert_allclose(scores["mean"], forest.predict(rows))
print("Mean at the two hours", scores["mean"])
print("Tree spread at the two hours", scores["spread"])

# %%
# Which features drive the predicted change?
# -------------------------------------------
# The baseline imputer fills absent features from the first observed hour of
# 2011. Both explanations use the same 16 combinations. Some combinations may
# be rare in the data. The comparison depends on this reference and does not
# measure causal effects. In each plot the baseline labelled E[f(X)]
# is the response at this single reference hour.


def explain(predictor: ProblyPredictor) -> None:
    """Explain one scalar response relative to the same observed hour."""
    game = TabularLocalExplanation(
        predictor, data=background, x=point, imputer="baseline", baseline=reference, normalize=False
    )
    values = ExactComputer(game)(index="SV", order=1)
    start, end = scores[predictor.output]
    np.testing.assert_allclose(values.baseline_value, start)
    np.testing.assert_allclose(sum(values[(i,)] for i in range(len(names))), end - start)
    waterfall_plot(
        values,
        feature_names=["Hour", "Working day", "Temperature", "Humidity"],
        abbreviate=False,
        show=True,
    )


explain(mean)

# %%
# Which features change the spread?
# ----------------------------------
# The baseline is now the standard deviation of the 50 predictions at the
# reference hour. A positive contribution increases the spread. Compare the
# labelled values across plots, as each waterfall has its own horizontal scale.

explain(spread)

# %%
# Moving from midnight to 8 am contributes about +109 rentals to the mean and
# +17 to the spread. Lower humidity has a small effect on the mean (about -3)
# but offsets much of the increase in spread (about -9). The observed count
# of 354 is far above the forest prediction of about 203. Agreement between
# trees alone cannot establish that a prediction is accurate.
