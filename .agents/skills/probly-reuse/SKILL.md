---
name: probly-reuse
description: Preserve the documented probly and shapiq pipelines when implementing or reviewing uncertainty integrations, games, representations, or decompositions.
---

# Reuse the two pipelines

Before designing or reviewing an uncertainty change, read an official worked example for each
relevant library. Verify the public entry points in the dependency revision used by the checkout.
Record the examples, reused APIs, and reason for any new adapter in the PR.

Trace both pipelines and the relevant transition with the local atlas (`get_pipeline` or
`atlas pipeline`). Search both libraries including their plots and examples before adding code.
Verify the actual implementation and axes. Distinguish a game explaining uncertainty from
variation across member explanations. Record a new handoff with source anchors in its own PR.

- **probly.** Follow the model transformation or wrapper when needed, construction of the
  representation, and quantification. Use existing measures and decompositions for the required
  uncertainty. Evaluate that uncertainty when the task calls for evaluation. Start with
  [Getting Started](https://pwhofman.github.io/probly/latest/getting_started.html), then compare
  [MC dropout](https://pwhofman.github.io/probly/latest/auto_examples/transformation/plot_dropout.html)
  or [subensembles](https://pwhofman.github.io/probly/stable/auto_examples/transformation/plot_subensemble_mnist.html).
- **shapiq.** Reuse the explainer, game, or imputer that fits the task. For a custom game, map a batch
  of Boolean coalitions to one scalar per row. Use the existing exact or budgeted computation and
  `InteractionValues` for explanations, plots, and serialization. Start with
  [Custom Games](https://shapiq.readthedocs.io/en/latest/auto_examples/basics/plot_custom_games.html)
  and [Games from ML Models](https://shapiq.readthedocs.io/en/latest/auto_examples/basics/plot_ml_games.html).

Use `pyproject.toml`, `uv.lock`, and the selected source to confirm availability and semantics.
An already trained ensemble can enter at the representation stage. A trained Torch head with
dropout can use a public sampler that activates the existing dropout during inference. Adding a
transformation that changes the model also changes what the game explains.

Keep the bridge focused on the scalar interface. Verify sample, row, and class axes, weights, log
base, fixed targets, masking, baseline semantics, reproducibility across batches and cache use,
and optional imports. Keep model uncertainty separate from imputation randomness and approximation
error. Use a small analytical or exhaustive check when changing package behavior and follow the
[contributor guide](../../../.github/CONTRIBUTING.md) for tests and public API changes.

If the needed dependency source is unavailable, state what was checked and what remains unverified.
