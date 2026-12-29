Can Models Agree and Still Be Wrong?
====================================

Keep the **cat on blue**. Switch the training pattern from **90%** to **100%**.
The **Disagreement (EU)** score falls. What happens to the predicted label?

Five classifiers (the **heads**) each train on 20 cats and 20 dogs.
At 90%, each head sees 18 cats on yellow and 18 dogs on blue. At 100%, the
background always matches the class. The bars show each head's probability
of **dog**. The ensemble predicts dog when the mean reaches 50%.

.. shapiq-demo:: probly
   :fallback: images/hero_probly_demo.png
   :alt: Five predictions for a cat on blue and the exact contributions of portrait and colour to their disagreement.

What did the heads learn?
--------------------------

At **50%**, half the cats and half the dogs have each background. Compare the same cat on yellow and
blue. The mean probability of dog stays below 0.1% for both. At **100%**, every
training dog was on blue. On blue the cat now gets about 69% probability of dog.
All five heads now predict dog. Their unanimous decision is wrong. Changing the background keeps the foreground fixed. Switching portraits
also changes pose, size and appearance.

Where does the uncertainty come from?
--------------------------------------

Select **90%**, **Cat** and **Blue**. The five heads now all pick cat, yet one
assigns about 29% probability to dog and another less than 0.1%. Each head is
a binary classifier. Its probabilities of cat and dog sum to one.

* **Total (TU)** measures the entropy of the mean class distribution.
* **Within (aleatoric, AU)** averages the five individual entropies. Uncertain predictions
  can reflect ambiguous inputs, limited training or model limitations.
* **Disagreement (epistemic, EU)** is TU minus AU. At 90% it is about 0.0845 nats for this
  input. At 100% it drops to 0.0338 nats even as the heads make a shared mistake.

The vote is unanimous in both settings. EU compares the full distributions
through entropy. It can fall even as the gap between the highest and lowest
dog probabilities grows, here from 28.7 to 32.5 percentage points.

These are ensemble-dependent quantities. Neither AU nor EU identifies an intrinsic
cause of uncertainty by itself. See :cite:p:`Wimmer.2023` for limitations.
The probabilities have no additional calibration. For two classes, TU is at most
the natural logarithm of two, about 0.6931 nats.

Why can a small Shapley value hide a large colour effect?
----------------------------------------------------------

Choose **90%** and **Disagreement**. The four images are the entire game.
Starting with the cat on yellow, one player replaces the cat with the dog and
the other changes yellow to blue. The upper panel follows the selected image.
The Shapley values always explain the change from cat on yellow to dog on blue,
averaging over both orders. Selecting another image changes the highlighted value,
while the two endpoints stay fixed. The table isolates the colour change in each order. A positive effect means more disagreement on blue.

.. list-table::
   :header-rows: 1
   :class: shapiq-table

   * - Order
     - From
     - To
     - Effect of blue
   * - Colour first
     - Cat on yellow
     - Cat on blue
     - +0.08435 nats
   * - Colour last
     - Dog on yellow
     - Dog on blue
     - −0.08182 nats

Colour raises disagreement for the cat and lowers it for the dog. Its **Shapley
value** (SV) averages these two effects, giving just +0.00126 nats. The **pair
interaction** (order-two k-SII) subtracts the first effect from the second,
giving −0.16617 nats. The two SVs already add to the overall change. The pair
describes how the effect depends on context and is reported separately.
All computations use unrounded values.

Do the heads explain their decisions alike?
-------------------------------------------

Open **Compare the five heads’ explanations** at **90%**. Choose **Individual
entropy**. For head 1, colour contributes about +0.290 nats. For head 4, it
contributes about −0.320 nats. Their signs differ. Averaging over all five gives
the colour contribution to AU. Switch to **P(dog)** to compare contributions
to the individual probabilities. Each row tracks the same head across all four
images. The spread between rows describes variation in explanations. It is
descriptive for these five heads and gives no confidence interval. The exact
calculation over all four images introduces no coalition sampling error.

How far does this generalise?
------------------------------

The two portraits were generated for this example. We also tested 100 held-out
photographs (50 per species) from `Oxford-IIIT Pet
<https://www.robots.ox.ac.uk/~vgg/data/pets/>`_. Each photograph appears twice,
once in each colour. These are **100 paired observations**. Aligned means cats
on yellow and dogs on blue. Reversed swaps both colours.

The columns show the training patterns for the same block 9 features as in the
demo. The first three rows count correct ensemble decisions and changes in the
predicted class when the background switches. The last row counts reversed
images on which all five heads were wrong.

.. list-table::
   :header-rows: 1
   :class: shapiq-table

   * - Block 9
     - 50%
     - 90%
     - 100%
   * - Correct, aligned
     - 94
     - 99
     - 100
   * - Correct, reversed
     - 98
     - 50
     - 8
   * - Class changed
     - 4
     - 49
     - 92
   * - All wrong, reversed
     - 0
     - 16
     - 83

With the final class token (CLS) and the same **100%** training groups, the
ensemble classified all 100 aligned images and 99 reversed images correctly.
Only one prediction changed. None of the reversed images fooled all five heads.

We deliberately chose mean patch features from block 9 of a frozen
`ViT-B/32 <https://huggingface.co/google/vit-base-patch32-384>`_ after exploring
several layers on a separate sample. This demonstration illustrates a possible
shortcut in this setup. It does not estimate its prevalence in vision models.

How does the game use probly?
-----------------------------

The five logistic heads train on disjoint groups, fixed across settings, and
share a backbone. The `probly representer
<https://pwhofman.github.io/probly/latest/guide/core_pillars.html#pillar-2-representation>`_
collects the five class distributions. :class:`~shapiq_games.probly.ProblyPredictor` uses probly's
mean prediction and entropy decomposition. All four inputs are known in advance.
We evaluate them once, put each score column into a separate :class:`~shapiq.Game`
and use :class:`~shapiq.ExactComputer` to compute contributions and interactions.
The browser selects the stored results for the chosen training pattern and measure.

See :doc:`the step-by-step example </auto_examples/basics/plot_probly_uncertainty>`
or the :ref:`API reference <games-probly>` to apply the pipeline.
The scripts in ``docs/source/demos/probly/compute/`` reproduce the fits and verify
the numbers from the recorded predictions.
