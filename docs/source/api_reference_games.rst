============
shapiq_games
============

.. grid:: 2 2 4 4
   :gutter: 2
   :class-container: shapiq-cards shapiq-cards-compact

   .. grid-item-card:: :octicon:`beaker` Synthetic
      :link: games-synthetic
      :link-type: ref
      :class-card: shapiq-card

      Values known in closed form

   .. grid-item-card:: :octicon:`workflow` Model-Specific
      :link: games-model-specific
      :link-type: ref
      :class-card: shapiq-card

      Trees, neighbors, kernels

   .. grid-item-card:: :octicon:`search` Explanation
      :link: games-explanation
      :link-type: ref
      :class-card: shapiq-card

      Local, global, uncertainty

   .. grid-item-card:: :octicon:`law` Valuation and Selection
      :link: games-valuation
      :link-type: ref
      :class-card: shapiq-card

      Data, features, ensembles

   .. grid-item-card:: :octicon:`dot-fill` Unsupervised
      :link: games-unsupervised
      :link-type: ref
      :class-card: shapiq-card

      Clusters and data

   .. grid-item-card:: :octicon:`git-branch` Causal
      :link: games-causal
      :link-type: ref
      :class-card: shapiq-card

      Confounding

   .. grid-item-card:: :octicon:`image` Image and Language
      :link: games-image-language
      :link-type: ref
      :class-card: shapiq-card

      Vision and text models

   .. grid-item-card:: :octicon:`tools` Utilities
      :link: games-utilities
      :link-type: ref
      :class-card: shapiq-card

      Helpers, constants, and types

.. automodule:: shapiq_games
   :no-members:

.. currentmodule:: shapiq_games

.. _games-synthetic:

Synthetic Games
---------------

Games whose interaction values are known in closed form.

.. autosummary::
   :toctree: generated/
   :nosignatures:

   DummyGame
   UnanimityGame
   SOUM
   RandomTableGame

.. _games-model-specific:

Model-Specific Games
--------------------

Games of models with an exact explainer in ``shapiq``, so their values are known for many
players.

.. autosummary::
   :toctree: generated/
   :nosignatures:

   PathDependentTreeGame
   InterventionalTreeGame
   KNNGame
   WeightedKNNGame
   ThresholdNNGame
   ProductKernelGame
   GraphGame

.. _games-explanation:

Explanation Games
-----------------

.. autosummary::
   :toctree: generated/
   :nosignatures:

   TabularLocalExplanation
   TabularGlobalExplanation
   TabularUncertaintyExplanation

To explain a scalar derived from a probly representation, supply a :class:`ProblyPredictor`
as the model for :class:`TabularLocalExplanation`. See :ref:`games-probly`.

.. _games-probly:

Probly Uncertainty Games
------------------------

The optional ``probly`` extra connects probly representations to scalar games. See the
:doc:`installation instructions <introduction/installation>` for installing from source.

* :class:`ProblyPredictor` wraps a caller-supplied representer and optional preprocessing. Use
  ``represent`` to get the representation with its member or sample structure intact, and
  ``evaluate_outputs`` to get one scalar per input row for each available output. Scalar evaluation
  calls preprocessing, representation and quantification one row at a time. Custom callbacks must
  preserve that row dimension. ``represent`` forwards the complete batch. Model fitting, sampler
  construction and input preparation are the caller's responsibility.
* :class:`ProblyGame` evaluates boolean coalitions. Supply ``preprocess`` when the representer needs
  model inputs derived from the coalitions.
* :class:`ImageProblyGame` uses the image regions as players. Its constructor supplies RGB
  images with a fixed fill for absent regions, as in the :ref:`digit example
  <probly-image-example>`. With ``ImageProblyGame.from_features``, a vision transformer
  handles missing regions and supplies class-token features to the predictor instead.

The built-in quantifier makes these outputs available.

.. list-table::
   :header-rows: 1
   :widths: 22 78
   :class: shapiq-table

   * - Output name
     - Meaning and availability
   * - ``"total"``
     - Entropy of a single categorical distribution or of the mean of an unweighted categorical
       sample, such as an ensemble's predictions.
   * - ``"aleatoric"``
     - Mean member entropy for an unweighted categorical sample.
   * - ``"epistemic"``
     - Total entropy minus mean member entropy for an unweighted categorical sample.
   * - ``"probability"``
     - Probability of a fixed ``class_index`` in the distribution or the sample mean. Supply
       ``class_index`` explicitly to enable it.

To retain individual outputs, pass ``member_ids=("A", "B")`` in the fixed order of the
sample. Select a key with ``predictor.output_key("entropy", member="A")``, or use
``"probability"`` with a fixed class index. For a scalar prediction, index the mapping
returned by ``evaluate_outputs`` with this key. An unnamed sample only records positions.
The caller must keep these positions aligned across all inputs. Reusing the same seed is
sufficient only when the stochastic computation consumes randomness in the same way.

Entropy uses natural logarithms with ``base=None`` (nats) or a finite base above one.
A custom quantifier owns its output names and can supply other
named scalar outputs. The built-in quantifier rejects weighted samples because the pinned
probly revision does not apply weights consistently to the entropy components.

Use ``for_output(name)`` to get a scalar game view compatible with the existing exact computers
and approximators. Each view has its own empty-coalition baseline. The default ``normalize=True``
subtracts that baseline from the named output. Use ``normalize=False`` for raw scores.
The image baseline depends on the selected pixel or token intervention.

Both games use a bounded in-memory cache that shares scalar outputs across views of the same
game. Set ``cache_size=0`` to disable this memoization. Callers can cache model inputs or extracted
features separately in their preprocessing. For example, an experiment can load saved feature
vectors using a coalition as the lookup key for ``ProblyGame``.

For vision transformers, bind an image and a patch-aligned grid with
:class:`vision.ViTRegionEncoder`. Supply the bound :class:`vision.ViTRegionFeatures` and a
predictor for the classification heads as in the :ref:`offline ViT example <probly-vit-example>`.

.. code-block:: python

   bound = encoder.bind(image, grid=(3, 3), mask_strategy="remove")
   game = ImageProblyGame.from_features(bound, predictor, normalize=False)
   benchmark = Benchmark(game.for_output("epistemic"))

Each call encodes distinct uncached masks in bounded batches. The predictor receives one
float32 class-token vector at a time and may convert it to the heads' tensor format in
``preprocess``. The bound encoder already handles the intervention. For both token strategies
``game.masked_image(mask)`` marks absent regions in gray only for display. To compare
approximators, pass the same scalar view to :class:`~shapiq_benchmark.Benchmark`.

For binary labels that can co-occur, evaluate one binary distribution per label. Each label
has its own probability and entropy components. The :ref:`Garage Solo walkthrough
<probly-demo-python>` applies this to four labels and compares an ensemble with
MC dropout. The marginal probabilities alone do not give the probability that two objects
are present together.

For CPU MC dropout, pass a probly ``Sampler`` and
``evaluation_context=torch_cpu_context(model)``. Scalar evaluation uses the same seed for each
singleton input. The built-in context restores the CPU random state and the model's training
flags. Supply an explicit context factory for other backends.

With a fixed ensemble in sample order, select an individual with
``game.for_output("probability", member="A")`` or ``game.for_output("entropy", member="A")``.
The first view requires a target class. The second measures the entropy of that member's
whole distribution. Disagreement requires multiple predictions. It has no individual
member view. The different views reuse the same prediction for each cached coalition.

For tabular data, pass a predictor to the existing :class:`TabularLocalExplanation`.
Its imputer supplies complete feature rows. For example, with a fitted classification
forest, a background matrix and one point to explain:

.. code-block:: python

   from probly.representer import representer
   from shapiq_games import ProblyPredictor, TabularLocalExplanation

   sample = representer(list(forest.estimators_), sample_axis=0)
   score = ProblyPredictor(sample, output="epistemic", base=2)
   game = TabularLocalExplanation(
       score, data=background, x=point, imputer="marginal",
       sample_size=10, random_state=42, normalize=False,
   )

This measures the disagreement in bits on each completed row before averaging over
imputations. Changing the imputation distribution changes the game.

To compare explanations across members, keep the target, units and intervention fixed.
The :ref:`digit example <probly-image-example>` shows the full comparison.

.. code-block:: python

   from shapiq import ExactComputer
   from shapiq.probly import summarize_explanations

   results = {
       key: ExactComputer(game.for_output("entropy", member=key))(index="SV", order=1)
       for key in ("A", "B")
   }
   summary = summarize_explanations(results)
   print(summary.mean[(0,)], summary.std[(0,)])

The mean contribution to member entropy coincides with the contribution to aleatoric
uncertainty for an equally weighted sample. Its spread describes how the members differ
in their explanations. It is not the contribution to epistemic uncertainty. For
complete exact k-SII results, pass ``implicit_zeros=True`` to restore zero terms omitted
by aggregation. Keep the default for partial results and compare only matching terms.

Keep supplied models and preprocessing fixed while a game or its cached views are
in use; construct a new game after training or changing the pipeline.

.. autosummary::
   :toctree: generated/
   :nosignatures:

   ProblyPredictor
   ProblyGame
   ImageProblyGame
   probly.torch_cpu_context

.. _games-valuation:

Valuation and Selection Games
-----------------------------

.. autosummary::
   :toctree: generated/
   :nosignatures:

   FeatureSelection
   DataValuation
   DatasetValuation
   EnsembleSelection
   RandomForestEnsembleSelection

.. _games-unsupervised:

Unsupervised Games
------------------

.. autosummary::
   :toctree: generated/
   :nosignatures:

   ClusterExplanation
   UnsupervisedData

.. _games-causal:

Causal Games
------------

.. autosummary::
   :toctree: generated/
   :nosignatures:

   GlobalConfoundingXAI
   LocalConfoundingXAI

.. _games-image-language:

Image and Language Games
------------------------

.. autosummary::
   :toctree: generated/
   :nosignatures:

   ImageClassifier
   ImageTextSimilarity
   SentimentAnalysis
   vision.ViTRegionEncoder
   vision.ViTRegionFeatures

To explain predictions or uncertainty over image regions using a probly representer, see
:class:`ImageProblyGame` under :ref:`games-probly` and the :ref:`worked image example
<probly-image-example>`.

:class:`vision.ViTRegionEncoder` exposes the feature stage of a vision transformer. A single
encoder can bind several images or compare how the same image is partially observed. With
``fill="blur"`` the encoder processes a filled RGB image. With ``mask_strategy="mask"`` each
absent patch contributes only its position embedding, even if the backbone has a learned mask
token. With ``mask_strategy="remove"``
the absent patch tokens leave the sequence. Both token modes retain the class token and the
original embeddings of visible patches. Each strategy yields its own empty-coalition output.

These are ways to evaluate a supplied backbone with missing regions. In ViT-Shapley,
:cite:t:`Covert.2023` train a surrogate to approximate conditional predictions and learn a separate
Shapley explainer. The :ref:`offline comparison <probly-vit-example>` shows how to combine the
available masking strategies with probly and compute exact Shapley values in shapiq.

.. _games-utilities:

Utilities
---------

The helpers and constants the games use, and the types of their arguments.

Helpers
~~~~~~~

.. autosummary::
   :toctree: generated/
   :nosignatures:

   causal.tabpfn_regressor
   language.SENTIMENT_MODEL_ID
   unsupervised.total_correlation
   vision.get_superpixels
   vision.grid_regions

.. _games-types:

Types
~~~~~

.. automodule:: shapiq_games.typing
   :no-members:

.. currentmodule:: shapiq_games.typing

.. autosummary::
   :toctree: generated/
   :nosignatures:

   Task
   PredictFunction
   Metric
   MetricName
   Loss
   LossName
   ImputerName
   Uncertainty
   PlayerSizes
   ClusterMethod
   ClusterScore
   ConfoundingMode
   MaskStrategy
   ImageModel
   ImageTextModel
   Fill
