Applications
============

.. container:: shapiq-gallery-hero

   .. image:: /_static/gallery/applications.svg
      :alt: Image patches, text tokens, and a table
      :class: shapiq-gallery-hero-image

   .. container:: shapiq-gallery-hero-text

      Shapley values and interactions for foundation models and real tasks: the tabular foundation
      model TabPFN, a sentiment classifier whose players are tokens, predictive uncertainty over
      vision transformer patches, and confounding bias in a causal effect estimate.

      The :ref:`Garage Solo example <probly-guitar-dog-example>` shows why the same mean prediction
      can hide different amounts of disagreement. It explains a dog and a guitar separately.

      The games come from ``shapiq_games``, and some examples download a pretrained model on first
      use. They show how to choose the players and the value of a coalition for a new kind of data.

.. rst-class:: shapiq-gallery-api

**Key API:** :class:`~shapiq.explainer.TabPFNExplainer` · :class:`~shapiq_games.SentimentAnalysis` ·
:class:`~shapiq_games.GlobalConfoundingXAI` · :func:`~shapiq.plot.sentence_plot`
