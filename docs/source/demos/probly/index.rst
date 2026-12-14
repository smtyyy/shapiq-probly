Explaining Predictive Uncertainty
=================================

.. rst-class:: shapiq-examples-lead

Choose a prediction and change which regions the model sees in *Garage Solo*. Use
**Try a question** for a guided comparison or open **Image and layout** to explore other scenes.

.. _probly-image-explorer:

.. shapiq-demo:: probly
   :step: detail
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
In a grid, use the arrow keys to move between buttons and Space to toggle a region.
**Reset** restores the initial Dog prediction on the full Garage Solo image.
For Garage Solo in the 6×6 layout, the local preview evaluates selections that are outside the
saved model predictions. Without that preview, the recorded presets remain available.
The 3×3 and named-region layouts already have saved predictions for every selection.
**Exit comparison** keeps the visible regions of the input you are editing. Changing the image or
region layout starts a new input because the region definitions change.

What you see
------------

**Prediction targets.** Dog, Guitar, Hat, and Lamp are separate presence questions. More than
one can be true in a scene. Changing the prediction target keeps the visible regions fixed.
Open **Prediction details** to see how individual predictions contribute to their mean.
Each dot shows the probability from one ensemble head or one MC dropout draw. Only the
horizontal position encodes probability. Dots stack vertically to keep close predictions
visible. The diamond marks their mean. Expand the list below the chart to inspect each value.

**Uncertainty.** Aleatoric uncertainty (AU) is the mean entropy of the individual binary
predictions. Epistemic uncertainty (EU) is the gap between the entropy of the mean prediction
and that mean entropy. Together they sum to total predictive uncertainty (TU), the entropy of
the mean. It is highest at a mean of 50% for a yes-or-no question. When the heads move closer
together near 50%, EU can fall as TU rises. These quantities describe the selected model
sample and its visible input.

**Visible regions.** Every region groups native vision-transformer patches. The model receives
its class token and the patch tokens for the selected regions. Gray shows where tokens were
removed. Named regions follow parts of the scene and can cover several objects.
Select a region on the **map** to inspect its contribution while keeping the input fixed.
Under **Map options**, turn off **Image overlay** to compare the colors against the scale.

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
with both regions and with neither region, then subtracts the two scores with one region alone. The local
contrast can have a different sign from the k-SII value.

**Exact and estimated explanations.** The 3×3 and named-region explanations use every
coalition. These exact games also show pair interactions from order-two k-SII. The 6×6
view uses KernelSHAP to estimate Shapley values and KernelSHAP-IQ to estimate pairwise
k-SII. These global maps stay fixed when the input changes. The model predicts for the
selected mask and the checks beneath the explanation show how estimates vary with budget
and seed. The grouping determines the players in each game, so
changing the grouping also changes the attribution.

.. _probly-training-coverage:

Training coverage
-----------------

Does the training data cover examples that resemble this one? The coverage comparison shows
the predictions on a verified photograph of a violin without a guitar. Both ensembles use
the same frozen backbone and training set size. The limited set includes verified guitar
negatives featuring other instruments, such as drums and pianos. The broader set swaps
those images for verified guitar negatives featuring violins and cellos.

.. shapiq-demo:: probly
   :step: coverage
   :fallback: demos/probly/violin.png
   :alt: A musician holds a violin and bow.

The predictions and their uncertainty can both change when the training data changes. The
held-out results describe the two test groups across paired training runs. The ordinary
test images form a separate group from the held-out violins and cellos.

Choose regions on the image or under **Input options** to change the input for both
ensembles together. Use **Explain coverage** directly above the map to explain either
ensemble or their difference.
In the difference map, the game value is the epistemic score with limited coverage minus
the score with broader coverage, for the same coalition. Each contribution explains part
of the change from the empty coalition to the whole image in this difference.

:ref:`Back to the image explorer <probly-image-explorer>`.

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
predictions, data files, and coverage comparison.
