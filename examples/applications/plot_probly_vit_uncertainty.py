"""Compare missing-patch strategies for ViT uncertainty
====================================================

Compare three ways to withhold parts of the same image while explaining a
vision transformer's predictive uncertainty. This example initializes a tiny
ViT and two fixed prediction heads locally, so it needs no downloads or
training. Install the optional ``shapiq[games,probly-torch]`` extras to run it.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import torch
from probly.representer import representer
from probly.transformation import cast
from transformers import ViTConfig, ViTImageProcessor, ViTModel

import shapiq
from shapiq_games.probly import ProblyGame, ProblyPredictor
from shapiq_games.vision import ViTRegionEncoder, ViTRegionFeatures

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
            torch.nn.Linear(config.hidden_size, 3).eval(),
            predictor_type="logit_classifier",  # ty: ignore[unknown-argument]
        )
        for _ in range(2)
    ]

processor = ViTImageProcessor(size={"height": side, "width": side})
encoder = ViTRegionEncoder(backbone, processor, batch_size=1)
ensemble = representer(heads, sample_axis=0)

# %%
# Three Ways to Withhold Patches
# ------------------------------
#
# Pixel blur replaces the absent region with a patch from a blurred copy.
# Null-token masking keeps the number and positions of the tokens, while each
# absent patch loses its image content. Token removal drops the absent patch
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
    "Null tokens": encoder.bind(image, grid=(2, 2), mask_strategy="mask"),
    "Token removal": encoder.bind(image, grid=(2, 2), mask_strategy="remove"),
}


def build_game(features: ViTRegionFeatures) -> ProblyGame:
    """Use the same ensemble and class index for a different coalition encoder."""

    def preprocess(coalitions: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(features(coalitions))

    predictor = ProblyPredictor(ensemble, preprocess=preprocess, class_index=0)
    return ProblyGame(features.n_players, predictor, normalize=False)


outputs = ("probability", "total", "aleatoric", "epistemic")
headings = ("P(0)", "Total (nats)", "Aleatoric (nats)", "Epistemic (nats)")
print("Raw coalition values, empty -> full")
print(f"{'Missing patches':<16}" + "".join(f"{heading:>20}" for heading in headings))
boundary_scores: dict[str, dict[str, np.ndarray]] = {}
explanations: dict[str, shapiq.InteractionValues] = {}
for name, features in feature_maps.items():
    game = build_game(features)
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
# The epistemic score measures disagreement between the two heads. Every map
# attributes the difference between the full-image score and the empty score
# of its own game. The scale is shared so equal colors indicate equal signed
# contributions in nats. To benchmark an approximator, pass one of these scalar
# game views to :class:`~shapiq_benchmark.Benchmark` and use
# :func:`~shapiq_benchmark.run` with the desired budgets and seeds.
#
# .. code-block:: python
#
#     from shapiq_benchmark import Benchmark, run
#
#     removal_game = build_game(feature_maps["Token removal"]).for_output("epistemic")
#     benchmark = Benchmark(removal_game)
#     results = run(
#         benchmark, [shapiq.KernelSHAP], budgets=[8, 16], index="SV", order=1, seeds=[0, 1]
#     )

limit = (
    max(
        abs(interaction_values[(player,)])
        for interaction_values in explanations.values()
        for player in range(interaction_values.n_players)
    )
    or 1.0
)
fig, axes = plt.subplots(1, 4, figsize=(10, 3), layout="constrained")
axes[0].imshow(image)
axes[0].set_title("Input regions")
axes[0].set_axis_off()
for ax, (name, features) in zip(axes[1:], feature_maps.items(), strict=True):
    shapiq.region_attribution_plot(
        explanations[name], features.regions, ax=ax, max_score=limit, colorbar=False
    )
    ax.set_title(name)
fig.colorbar(axes[-1].images[0], ax=list(axes[1:]), label="Epistemic Shapley value (nats)")
plt.show()
