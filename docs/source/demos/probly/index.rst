Explaining Predictive Uncertainty
=================================

.. rst-class:: shapiq-examples-lead

Does the ensemble disagree about the guitar? Do the same heads give the guitar neck
similar contributions? These are two different questions. Choose an object in *Garage Solo*
and toggle numbered regions in **Visible input**. Select a score and a region on the map.
Open **Try a question** for a prepared comparison.

.. _probly-image-explorer:

.. shapiq-demo:: probly
   :fallback: demos/probly/garage.png
   :alt: A dog wearing a sombrero holds an electric guitar under a lamp in a garage.

Compare two inputs
------------------

Choose **Compare inputs** above the image to use the current selection as A. B starts with the
same visible regions and is selected for editing. Switch between **A** and **B** to edit each
input separately. The table shows B minus A whichever input you are editing. Both inputs use
the selected target and model. The probability change is in percentage points (pp).
Differences are computed before rounding, so subtracting the displayed values can give
a slightly different result.

A guided question starts with two prepared inputs. Switching between A and B lets you answer the
question with those inputs. Editing a mask or changing the target, model or explanation switches
to the regular A/B controls. **Leave guide** does the same without an edit. Both masks and the
table stay in place. Choose the question again to reload its original inputs.

Select regions on the image or use the numbered buttons under **Input options**.
Use Tab and Space to toggle the corresponding named buttons. Select **Show all**,
**Clear all** or one of the prepared inputs to replace the current selection.
**Exit comparison** keeps the input you are editing. **Reset** returns to the full image,
the Dog label, the three heads and the disagreement map.

What you see
------------

**Prediction targets.** Dog, Guitar, Hat, and Lamp are separate presence questions about the
image. More than one can be true. The model uses the visible regions as evidence and can
still assign a positive probability to a hidden object. Changing the prediction target
keeps the visible regions fixed.
Open **Prediction details** to see how individual predictions contribute to their mean.
Each dot shows the probability from one ensemble head or one MC dropout draw. Only the
horizontal position encodes probability. Dots stack vertically to keep close predictions
visible. The diamond marks their mean. Expand the list below the chart to inspect each value.

**Uncertainty.** Aleatoric uncertainty (AU) is the mean entropy of the individual binary
predictions. Epistemic uncertainty (EU) is the gap between the entropy of the mean prediction
and that mean entropy. Before rounding, AU + EU equals total predictive uncertainty (TU), the
entropy of the mean. It peaks at a mean of 50% for a yes-or-no question. When the heads move closer
together near 50%, EU can fall as TU rises. These quantities describe the selected model
sample and its visible input. AU can be high because an informative region was hidden.
It does not establish that the label is inherently noisy. Low EU means the predictions
agree, even when they are all wrong. All heads share one frozen image encoder.

**Visible regions.** Every region groups native vision-transformer patches. The model receives
its class token and the patch tokens for the selected regions. Gray shows where tokens were
removed. Named regions follow parts of the scene and can cover several objects.
Selecting a region on the **map** keeps the input fixed. Hover over a region to preview
its contribution. Press Escape to dismiss the preview without changing your selection.
Under **Map options**, use **Inspect region** to select a region from a list.
Turn off **Image overlay** to compare the colors against the scale.

**Contributions.** Choose probability (P), AU, EU, or TU directly above the Shapley map. Changing
the visible regions updates the prediction table. The map stays fixed because it explains the
chosen score across all coalitions. Each contribution averages the effect of adding its region.
The contributions sum to the full-image score minus the empty-coalition score. The empty
coalition passes only the class token. A positive contribution raises the chosen score on
average. Probability contributions are in percentage points and entropy contributions are in
nats.
For a fixed label and score, the same color scale is used across model samples. When you
change the target or score, read the accompanying scale and signed values.

**Pairs.** Use **Map options** to open the pair view and choose two regions.
Their order-two k-SII value summarizes the pair's non-additive effect across the game. The
local comparison holds the other visible regions of the active input fixed. It adds the scores
with both regions and with neither region, then subtracts the two scores with one region alone.
All four scores enter the calculation before rounding. For a small effect, using the displayed
values can even change the sign. The local contrast can also differ in sign from the k-SII
value because each context can give a different result.

From one change to a contribution
---------------------------------

Try **Stability**. Input A shows the guitar body (5). B adds the neck (6).
The three heads increase their Guitar probabilities by 24.22, 43.59 and 46.96 percentage
points. Their average change is **+38.26 pp for that one input**. The Shapley value of
the neck, averaged over all orders in which the twelve regions could be revealed, is
**+12.75 pp** for the mean prediction.

Expand **Compare contributions** for the signed contributions of each head or dropout
draw. Choose **P** to explain each member's probability or **AU** to explain each
member's own binary entropy. Their mean gives the corresponding map value because
Shapley values and k-SII are linear in the game. This also applies to the pair view.
The standard deviation (SD) describes the spread of the contributions across these
three heads or 32 draws, with equal weights and divisor 3 or 32. It is descriptive.
It gives neither a confidence interval nor the uncertainty of the EU estimate.
TU and EU depend on the sample as a whole, so their maps have no per-member SD.

Try **Pairs**. With every other region hidden, the joint effect of body and neck
is **+51.99 pp**. Across contexts, the k-SII value is **−13.84 pp**. The neck may
provide information already available from other visible regions. Add regions in the
input to see the local contrast change. The global pair stays fixed.

How it was computed
-------------------

A frozen ViT-B/32 backbone processes the visible patches. Three independently fitted heads
predict the presence of four labels using verified Open Images annotations. Missing annotations
are treated as unknown. The ensemble uses the fitted heads in evaluation mode. MC dropout
reuses the first fitted head and samples its dropout masks with the backbone frozen. The
generated garage scene is reserved for demonstration.

.. list-table:: Ensemble performance on verified labels in the held-out Open Images sample
   :header-rows: 1

   * - Label
     - Present / absent
     - Log-loss (nats)
     - Brier score
   * - Dog
     - 83 / 80
     - 0.330
     - 0.105
   * - Guitar
     - 81 / 79
     - 0.303
     - 0.089
   * - Hat
     - 81 / 81
     - 0.529
     - 0.173
   * - Lamp
     - 82 / 81
     - 0.856
     - 0.297

Lower log-loss and Brier scores are better. Lamp is the weakest target on this sample. Its
Brier score exceeds the constant-50% baseline of 0.25. Its maps explain how this classifier
responds to visible regions. The :download:`training report <assets/training.json>` contains the
split counts, metrics for both sampling methods, and fit settings. The test sample was selected
by label quotas, so its label frequencies reflect the sampling protocol.

The training data exclude the demo image. The twelve regions group 144 native tokens.
A region name describes the main content of that group, and a group may include other
objects. All 4,096 combinations were evaluated with the same encoder. The browser
uses the stored predictions and exact explanations. Changing a mask does not train a
new model. The empty input passes only the class token.

.. _probly-demo-python:

Reproduce a map in Python
-------------------------

The fitted ensemble uses ``probly.representer.representer``. For MC dropout, the
``Sampler`` receives the first trained head only. Each feature row has the same shape,
and the CPU context resets the same seed for each row. This keeps the dropout masks
aligned across coalitions for this head. A fixed seed alone would be insufficient if
different inputs consumed different numbers of random draws.

Run the following from the repository root with the optional ``shapiq[probly]`` extra.
The saved probabilities already contain all four labels for both methods. We select
one label, keep each member in the same position, and reconstruct its binary distribution.
Each row of the game is indexed by a twelve-bit mask, with region 0 as the highest bit.

.. code-block:: python

    import json
    from pathlib import Path

    import numpy as np
    from probly.representation.distribution import create_categorical_distribution
    from probly.representation.sample import create_sample

    from shapiq import ExactComputer
    from shapiq.probly import summarize_explanations
    from shapiq_games.probly import ProblyGame, ProblyPredictor

    path = Path("docs/source/demos/probly/assets/garage-parts.json")
    data = json.loads(path.read_text(encoding="utf-8"))
    sample = data["methods"]["ensemble"]["Guitar"]
    ids = sample["memberIds"]
    p = np.asarray(sample["members"])  # coalition, member
    n = len(data["names"])
    bits = 1 << np.arange(n - 1, -1, -1)


    def represent(rows: np.ndarray) -> object:
        present = p[rows @ bits].T
        outcomes = np.stack((1 - present, present), axis=-1)
        members = [create_categorical_distribution(values) for values in outcomes]
        return create_sample(members, sample_axis=0)


    predictor = ProblyPredictor(represent, class_index=1, member_ids=ids)
    game = ProblyGame(n, predictor, normalize=False)
    eu = ExactComputer(game.for_output("epistemic"))(index="SV", order=1)
    member_sv = {
        name: ExactComputer(game.for_output("probability", member=name))(index="SV", order=1)
        for name in ids
    }
    summary = summarize_explanations(member_sv, implicit_zeros=True)
    print("Neck contribution to disagreement (nats)", eu[(6,)])
    print("Mean neck contribution to P (pp)", 100 * summary.mean[(6,)])
    print("SD across member contributions (pp)", 100 * summary.std[(6,)])

For dropout draws select ``"dropout"`` instead of ``"ensemble"`` and rerun the example.
For individual entropies use ``game.for_output("entropy", member=name)`` and report
the resulting numbers directly in nats. For the pair, use ``index="k-SII", order=2``
and look up ``(5, 6)``. The :ref:`probly API guide <games-probly>` describes other
representers and measures. See the :download:`computation guide <compute/README.md>`
and :download:`prediction provenance <assets/predictions.json>` for data preparation,
model identity and checksums.
