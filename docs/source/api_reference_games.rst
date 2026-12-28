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

Explaining Uncertainty with probly
------------------------------------

:doc:`Two moons <auto_examples/basics/plot_probly_uncertainty>` shows how two predictions
at 50% can have different explanations. :doc:`Bike rentals
<auto_examples/applications/plot_probly_bike_sharing>` uses regression instead.
Install the :ref:`optional extras <install-probly>` for your model.

A coalition follows the same path for each measure.

#. A game constructs inputs from the selected players. Pass a predictor directly to
   :class:`TabularLocalExplanation` for standard imputation, use :class:`probly.ImageProblyGame`
   for image regions, or supply your own coalition mapping to :class:`probly.ProblyGame`.
#. The `probly representer
   <https://pwhofman.github.io/probly/latest/api/probly.representer.representer_function.html#probly.representer.representer>`_
   returns a distribution, a sample or another representation. Keep the same class order,
   target and member identities throughout the game.
#. :class:`probly.ProblyPredictor` uses probly's entropy decomposition or your own measures.
   The class probability refers to one fixed class. The entropies describe the entire
   distribution over classes, even when a target class is set. Each game view
   supplies **one scalar per coalition** to the usual exact computer, approximators or
   benchmark. Use ``normalize=False`` to keep the empty coalition's actual value.
   Output views share a bounded cache of scalar results. Keep the model and preprocessing fixed.
   After a change, construct a new predictor and game so that cached outputs, precomputed
   tables and baselines stay consistent.

.. list-table::
   :header-rows: 1
   :class: shapiq-table

   * - Representation
     - Outputs and conventions
   * - One categorical distribution
     - ``total`` entropy and, for a fixed ``class_index``, ``probability``.
       The last axis indexes classes. Entropy is in nats unless ``base`` is set.
   * - Unweighted sample of categorical distributions
     - Also ``aleatoric`` (mean entropy) and ``epistemic`` (entropy of the mean minus
       mean entropy). Weighted samples need a custom quantifier with consistent weights.
   * - Named members of that sample
     - Supply stable ``member_ids`` to enable ``game.for_output("entropy", member=...)``
       or ``"probability"`` for a fixed class.
   * - Other representations
     - Pass a mapping of names to measures, e.g. ``{"variance": sample_variance}`` for
       numeric samples or ``{"size": conformal_set_size}`` for one-hot conformal sets.
       A callable can return a mapping or a probly decomposition, e.g.
       ``SecondOrderVarianceDecomposition`` on unweighted Gaussian samples.
       Set ``output`` to a returned name. Each measure must return a finite real vector of
       shape ``(1,)`` for one input row. Use stable names and define units in the quantifier.

See the `probly guide <https://pwhofman.github.io/probly/latest/guide/core_pillars.html>`_
for the representation and quantification steps. A custom measure need not be additive.

**How stable is the explanation?** Compute a separate game for each fixed model or draw.
Use :func:`~shapiq.probly.summarize_explanations` or :func:`~shapiq.plot.member_plot`
on comparable results. Variation of a member's Shapley value differs from the Shapley value
of model disagreement. Keep the imputer fixed and use exact computation where feasible
to separate model variation from approximation noise. For CPU dropout, use a probly sampler
with :func:`probly.torch_cpu_context`. Resetting the seed only aligns draws if the sequence
and shapes of random operations stay the same, for example on a fixed-width head.

.. autosummary::
   :toctree: generated/
   :nosignatures:

   probly.ProblyPredictor
   probly.ProblyGame
   probly.ImageProblyGame
   probly.torch_cpu_context

.. _probly-vit:

Grouping ViT patches
~~~~~~~~~~~~~~~~~~~~~

:class:`vision.ViTRegionEncoder` also works independently of probly.
Assign every patch to a player on the native token grid, or pass ``grid=(rows, columns)``.
With ``mask_strategy="remove"``, the encoder retains visible patch positions and the class token.
A gray preview of removed regions is only a display aid. The empty coalition can be far from
the training distribution.

This offline example with the ``games`` and ``probly`` extras checks the wiring on a tiny
random model. For real explanations, fit the heads on the same encoder's ``encode_images``
features and use the same preprocessing at prediction time.

.. code-block:: python

   import numpy as np
   import torch
   from probly.representer import representer
   from probly.transformation import cast
   from transformers import ViTConfig, ViTImageProcessor, ViTModel

   from shapiq_games.probly import ImageProblyGame, ProblyPredictor
   from shapiq_games.vision import ViTRegionEncoder

   config = ViTConfig(
       image_size=16, patch_size=8, hidden_size=16, num_hidden_layers=1,
       num_attention_heads=4, intermediate_size=32,
   )
   processor = ViTImageProcessor(size={"height": 16, "width": 16})
   with torch.random.fork_rng(devices=[]):
       torch.default_generator.manual_seed(7)
       encoder = ViTRegionEncoder(ViTModel(config, add_pooling_layer=False), processor)
       heads = [
           cast(torch.nn.Linear(16, 2).double().eval(), predictor_type="logit_classifier")
           for _ in range(3)
       ]
   image = np.random.default_rng(42).integers(256, size=(16, 16, 3), dtype=np.uint8)
   regions = np.array([[0, 0], [1, 0]])
   features = encoder.bind(image, patch_regions=regions, mask_strategy="remove")
   predictor = ProblyPredictor(
       representer(heads, sample_axis=0),
       preprocess=lambda rows: torch.as_tensor(rows, dtype=torch.float64),
       class_index=1,
   )
   game = ImageProblyGame.from_features(features, predictor, normalize=False)
   scores = game.for_output("epistemic")(np.array([[False, True], [True, True]]))
   assert scores.shape == (2,) and np.isfinite(scores).all()

.. autosummary::
   :toctree: generated/
   :nosignatures:

   vision.ViTRegionEncoder
   vision.ViTRegionFeatures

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
