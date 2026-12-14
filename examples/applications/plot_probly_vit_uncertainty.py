"""Compare missing-patch strategies for ViT uncertainty
====================================================

Compare three ways to withhold parts of the same image while explaining a
vision transformer's predictive uncertainty. This example initializes a tiny
ViT and two fixed prediction heads locally, so it needs no downloads or
training. Install the optional ``shapiq[benchmark,probly-torch]`` extras to run it.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import torch
from probly.representer import representer
from probly.transformation import cast
from transformers import ViTConfig, ViTImageProcessor, ViTModel

import shapiq
from shapiq_benchmark import Benchmark, run
from shapiq_games.probly import ImageProblyGame, ProblyPredictor
from shapiq_games.vision import ViTRegionEncoder

# %%
# .. _probly-vit-example:
#
# One Image and One Ensemble
# --------------------------
#
# Four colored regions are the players. Each region is a group of four native
# patch tokens. The two heads share the same ViT encoder and predict the same
# three synthetic classes from its class-token features. Their weights are fixed
# throughout. The randomly initialized models illustrate the mechanics of the
# comparison.

side = 16
colors = np.array(
    [[[230, 82, 61], [242, 188, 62]], [[41, 138, 139], [81, 92, 175]]], dtype=np.uint8
)
image = colors.repeat(side // 2, axis=0).repeat(side // 2, axis=1)
config = ViTConfig(
    image_size=side,
    patch_size=4,
    hidden_size=16,
    num_hidden_layers=1,
    num_attention_heads=4,
    intermediate_size=32,
    initializer_range=0.15,
)
with torch.random.fork_rng(devices=[]):
    torch.default_generator.manual_seed(7)
    backbone = ViTModel(config, add_pooling_layer=False)
    heads = [
        # The probly transformation decorator adds the predictor_type argument at runtime.
        cast(
            torch.nn.Linear(config.hidden_size, 3).double().eval(),
            predictor_type="logit_classifier",  # ty: ignore[unknown-argument]
        )
        for _ in range(2)
    ]

processor = ViTImageProcessor(size={"height": side, "width": side})
encoder = ViTRegionEncoder(backbone, processor, batch_size=4)
ensemble = representer(heads, sample_axis=0)

# %%
# Three Ways to Withhold Patches
# ------------------------------
#
# Pixel blur replaces the absent region with a patch from a blurred copy.
# Zero-content masking replaces each absent patch by its position embedding
# alone, even if the backbone has a learned mask token. Token removal drops the absent patch
# tokens. Both token modes preserve the class token and the original positions
# of all visible patches. Each mode defines an empty coalition for the same
# full image and model.
#
# In ViT-Shapley :cite:p:`Covert.2023`, attention masking supports a surrogate
# trained to predict from partial inputs. Their separately trained explainer
# estimates patch Shapley values in one pass. This comparison directly evaluates
# the supplied backbone and computes Shapley values by enumerating the game.

feature_maps = {
    "Pixel blur": encoder.bind(image, grid=(2, 2), fill="blur"),
    "Position only": encoder.bind(image, grid=(2, 2), mask_strategy="mask"),
    "Token removal": encoder.bind(image, grid=(2, 2), mask_strategy="remove"),
}


# %%
# Explain the Same Output in Each Game
# ------------------------------------
#
# The encoder groups missing coalition evaluations into batches. The predictor
# receives the resulting class tokens one row at a time. Only the heads need
# double precision here. We fix the target for P(0) and compute the three
# entropies over all classes. Each game shares its scalar cache across views.


def head_inputs(features: np.ndarray) -> torch.Tensor:
    """Convert class tokens to the heads' tensor format."""
    return torch.as_tensor(features, dtype=torch.float64)


predictor = ProblyPredictor(ensemble, preprocess=head_inputs, class_index=0)
games = {
    name: ImageProblyGame.from_features(bound, predictor, normalize=False)
    for name, bound in feature_maps.items()
}
outputs = ("probability", "total", "aleatoric", "epistemic")
headings = ("P(0)", "Total (nats)", "Aleatoric (nats)", "Epistemic (nats)")
print("Raw coalition values, empty -> full")
print(f"{'Missing patches':<16}" + "".join(f"{heading:>20}" for heading in headings))
boundary_scores: dict[str, dict[str, np.ndarray]] = {}
explanations: dict[str, shapiq.InteractionValues] = {}
for name, game in games.items():
    views = {output: game.for_output(output) for output in outputs}
    boundaries = shapiq.get_explicit_subsets(game.n_players, [0, game.n_players])
    scores = {output: view(boundaries) for output, view in views.items()}
    boundary_scores[name] = scores
    np.testing.assert_allclose(
        scores["total"], scores["aleatoric"] + scores["epistemic"], atol=1e-7
    )
    summaries = [f"{values[0]:.4f} -> {values[1]:.4f}" for values in scores.values()]
    print(f"{name:<16}" + "".join(f"{summary:>20}" for summary in summaries))
    shapley_values = shapiq.ExactComputer(views["epistemic"])(index="SV", order=1)
    np.testing.assert_allclose(
        sum(shapley_values[(player,)] for player in range(game.n_players)),
        scores["epistemic"][1] - scores["epistemic"][0],
        atol=1e-7,
    )
    explanations[name] = shapley_values

for output in outputs:
    full_scores = [scores[output][1] for scores in boundary_scores.values()]
    np.testing.assert_allclose(full_scores, [full_scores[0]] * len(full_scores), atol=1e-7)

# %%
# Attribute Model Disagreement
# ----------------------------
#
# Epistemic uncertainty (EU) measures disagreement between the two heads. Every map
# attributes the difference between the full-image score and the empty score
# of its own game. The scale is shared so equal colors indicate equal signed
# contributions in nats. Red regions increase disagreement on average across
# contexts. Blue regions reduce it. Pixel blur retains most of the color in
# each quadrant of this image, so its contributions are nearly white.

limit = (
    max(
        abs(interaction_values[(player,)])
        for interaction_values in explanations.values()
        for player in range(interaction_values.n_players)
    )
    or 1.0
)
fig, axes = plt.subplots(1, 4, figsize=(10, 3), layout="constrained")
reference = games["Token removal"]
shapiq.region_attribution_plot(
    explanations["Token removal"],
    reference.regions,
    image=reference.image,
    overlay_alpha=0,
    ax=axes[0],
    show_region_ids=True,
    colorbar=False,
)
axes[0].set_title("Input regions")
for ax, (name, game) in zip(axes[1:], games.items(), strict=True):
    shapiq.region_attribution_plot(
        explanations[name],
        game.regions,
        ax=ax,
        max_score=limit,
        show_region_ids=True,
        colorbar=False,
    )
    ax.set_title(name)
fig.colorbar(axes[-1].images[0], ax=list(axes[1:]), shrink=0.76, label="EU Shapley value (nats)")
plt.show()

# %%
# Benchmark the Approximation
# ---------------------------
#
# Hold the token-removal game and both heads fixed. For each seed, compare
# KernelSHAP's Shapley values and KernelSHAP-IQ's singleton and pair terms
# against the corresponding exact explanation. The root mean squared error
# (RMSE) measures approximation error in nats. It is separate from the
# disagreement between heads. With all 16 coalitions the error should be
# close to zero. Two seeds illustrate the procedure on this small game.

benchmark = Benchmark(reference.for_output("epistemic"))
for method, index, order in ((shapiq.KernelSHAP, "SV", 1), (shapiq.KernelSHAPIQ, "k-SII", 2)):
    results = run(benchmark, [method], budgets=[12, 16], index=index, order=order, seeds=[0, 1])
    if not results["status"].eq("ok").all():
        raise RuntimeError(results[["status", "error"]].to_string(index=False))
    results["RMSE (nats)"] = np.sqrt(results["mse"])
    print(
        results[["approximator", "index", "budget", "seed", "RMSE (nats)"]].to_string(index=False)
    )
