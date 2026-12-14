Explaining Predictive Uncertainty
=================================

.. rst-class:: shapiq-examples-lead

Choose a prediction and change which regions the model sees in *Garage Solo*.
Open **Image and layout** to explore the other scenes.

.. _probly-image-explorer:

.. shapiq-demo:: probly
   :step: detail
   :fallback: demos/probly/garage.png
   :alt: A dog wearing a sombrero holds an electric guitar under a lamp in a garage.

Select regions on the image or use the numbered buttons under **Input options**.
The 3×3 and named-region layouts have saved predictions for every selection.
In the 6×6 layout choose one of four measured inputs. Its global maps are estimated.
Local pair contrasts are available only in the exhaustive games.

What you see
------------

**Prediction targets.** Dog, Guitar, Hat, and Lamp are separate presence questions. More than
one can be true in a scene. Changing the prediction target keeps the visible regions fixed.
Open **Prediction details** to see how individual predictions contribute to their mean.
Each dot shows the probability from one ensemble head or one MC dropout draw. The diamond marks
their mean.

**Uncertainty.** Aleatoric uncertainty (AU) is the mean entropy of the individual binary
predictions. Epistemic uncertainty (EU) is the gap between the entropy of the mean prediction
and that mean entropy. Together they sum to total predictive uncertainty (TU), the entropy of
the mean. It is highest at a mean of 50% for a yes-or-no question. When the heads move closer
together near 50%, EU can fall as TU rises. These quantities describe the selected model
sample and its visible input.

**Visible regions.** Every region groups native vision-transformer patches. The model receives
its class token and the patch tokens for the selected regions. Gray shows where tokens were
removed. Named regions follow parts of the scene and can cover several objects.

**Contributions.** Choose probability, AU, EU, or TU directly above the Shapley map. Changing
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
local comparison holds the other visible regions of the active input fixed. It adds the scores with both regions
and with neither region, then subtracts the two scores with one region alone. The local
contrast can have a different sign from the k-SII value.

**Exact and estimated explanations.** The 3×3 and named-region explanations use every
coalition. These exact games also show pair interactions from order-two k-SII. The 6×6
view uses KernelSHAP to estimate Shapley values and KernelSHAP-IQ to estimate pairwise
k-SII. These global maps stay fixed when the input changes. The model predicts for the
selected mask and the checks beneath the explanation show how estimates vary with budget
and seed. The grouping determines the players in each game, so
changing the grouping also changes the attribution.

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

The heads pass their binary class distributions to ``probly``, which builds the sample and
computes the uncertainty scores. A :class:`~shapiq_games.ProblyGame` selects one scalar per
Boolean coalition. ``shapiq`` uses the game to compute Shapley values and interactions. The
browser reads the recorded scores and explanations.

The :ref:`Garage Solo example <probly-guitar-dog-example>` shows the Python workflow with saved
model predictions. The :ref:`probly API guide <games-probly>` explains how to pass a different
representer or uncertainty measure to the same game interface.
The :download:`computation guide <compute/README.md>` documents how to reproduce this demo's
predictions and browser data.
