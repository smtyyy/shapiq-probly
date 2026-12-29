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

.. _games-probly:

Predictive uncertainty with probly
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For entropy in bits from a random forest classifier, see :class:`TabularUncertaintyExplanation`.
For other ensembles, samplers or scalar measures, install the ``probly`` extra (Python 3.12 to
3.14). From a checkout, run ``pip install ".[probly]"``. The
:doc:`two moons example <auto_examples/basics/plot_probly_uncertainty>` explains disagreement.
The :doc:`bike rental example <auto_examples/applications/plot_probly_bike_sharing>` compares
the mean and spread of numeric predictions.

#. A game such as :class:`TabularLocalExplanation` builds the input for each coalition.
#. A `probly representer
   <https://pwhofman.github.io/probly/latest/api/probly.representer.representer_function.html#probly.representer.representer>`_
   retains the predictive distribution or sample. Keep the class order, member identities and
   model parameters fixed.
#. :class:`probly.ProblyPredictor` requests one scalar from this representation for the game.
   Exact and approximate methods can explain that scalar as usual. Use ``normalize=False``
   to retain the response to the empty coalition.

.. list-table::
   :header-rows: 1
   :class: shapiq-table

   * - Representation
     - Outputs
   * - Categorical distribution
     - ``total`` entropy over all classes, in nats by default. A fixed ``class_index``
       also enables ``probability`` for that class.
   * - Unweighted sample of categorical distributions
     - Entropy of the mean distribution (``total``), mean entropy (``aleatoric``), their
       difference (``epistemic``) and optionally the mean class probability. Use
       ``member_ids`` and ``predictor.output_key("entropy", member="M1")`` for one member.
   * - Other representations or weighted samples
     - Supply named measures or a callable returning a mapping or a probly decomposition.
       For example, use ``{"variance": sample_variance}`` on a numeric sample. Each measure
       returns one finite real number per row, with shape ``(1,)`` for a single row.
       Specify units and weight conventions appropriate for the measure.

Use ``predictor.evaluate_outputs(rows, outputs=...)`` to select several measures from the same
representation. Omitting ``outputs`` requests all of them. A custom callable may compute
additional quantities internally. For stochastic predictions provide an evaluation context,
such as :func:`probly.torch_cpu_context`. Matching random seeds only aligns the draws when
random operations run in the same order and with the same shapes for each row.

To study variation **between explanations**, first explain each fixed member's prediction.
Use :func:`~shapiq.summarize_explanations` to align the results. For further quantification,
``probly.representation.sample.create_sample(summary.values, sample_axis=0)`` treats members
as samples. The spread of a contribution differs from the contribution to disagreement.
Approximate explanations can also vary because of estimation error.

.. autosummary::
   :toctree: generated/
   :nosignatures:

   probly.ProblyPredictor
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
