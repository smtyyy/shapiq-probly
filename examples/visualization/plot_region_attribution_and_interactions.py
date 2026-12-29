"""
Which Image Regions Change Model Disagreement?
================================================

Both models predict “Egyptian cat” for this photo. Which regions bring their
predictions closer together, and which work differently in combination?
We plot the same score twice, first for individual regions and then for pairs.

We use the `Chelsea photograph <https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.chelsea>`_
from scikit-image and two ImageNet classifiers,
`SqueezeNet 1.0 <https://docs.pytorch.org/vision/0.24/models/generated/torchvision.models.squeezenet1_0.html>`_
and `1.1 <https://docs.pytorch.org/vision/0.24/models/generated/torchvision.models.squeezenet1_1.html>`_.
Install the ``games`` and ``probly`` extras. The first run downloads about 10 MB of weights.
"""

from __future__ import annotations

from functools import partial

import matplotlib.pyplot as plt
import numpy as np
import torch
from probly.representer import representer
from probly.transformation import cast
from skimage import data
from torchvision.models import (
    SqueezeNet1_0_Weights,
    SqueezeNet1_1_Weights,
    squeezenet1_0,
    squeezenet1_1,
)
from torchvision.transforms.functional import center_crop, normalize, resize, to_pil_image

from shapiq import ExactComputer
from shapiq_games.probly import ProblyPredictor
from shapiq_games.vision import get_superpixels, image_outputs

# %%
# Measure disagreement across all classes
# ----------------------------------------
# Both models use the same crop, normalization and class order. Segment the
# crop once so that the models and the plots see the same nine regions.
# Subtract one to get player IDs 0 to 8. Hidden regions stay blurred.

recipe = SqueezeNet1_0_Weights.DEFAULT.transforms()
resized = resize(to_pil_image(data.chelsea()), recipe.resize_size)
image = np.asarray(center_crop(resized, recipe.crop_size))
regions = get_superpixels(image, n_segments=9) - 1
models = [
    squeezenet1_0(weights=SqueezeNet1_0_Weights.DEFAULT).eval(),
    squeezenet1_1(weights=SqueezeNet1_1_Weights.DEFAULT).eval(),
]


def preprocess(images: np.ndarray) -> torch.Tensor:
    """Normalize a batch of cropped RGB images for both models."""
    pixels = torch.from_numpy(images).permute(0, 3, 1, 2).float() / 255
    return normalize(pixels, recipe.mean, recipe.std)


# %%
# probly turns the logits into distributions over 1,000 classes. Epistemic
# uncertainty (EU) is the entropy of their mean minus their mean entropy.
# The two models agree on a top class even in the fully blurred image,
# but their full distributions differ. These results depend on the models
# and on how we hide regions.

classifiers = [cast(model, predictor_type="logit_classifier") for model in models]
predictor = ProblyPredictor(representer(classifiers, sample_axis=0), preprocess=preprocess)
evaluate = partial(predictor.evaluate_outputs, outputs=("epistemic",))
games = image_outputs(image, evaluate, regions=regions, fill="blur", normalize=False)
with torch.inference_mode():
    game = games.for_output("epistemic")
    computer = ExactComputer(game)
    contributions = computer(index="SV", order=1)
    interactions = computer(index="SII", order=2)

print(f"Blurred: {game.empty_coalition_value:.4f} nats")
print(f"Original: {game.grand_coalition_value:.4f} nats")

# %%
# Which regions increase or decrease disagreement?
# ------------------------------------------------
# Revealing region 1 on the forehead reduces EU on average (blue), while
# region 4 around the eye on the left of the photo increases it (pink).
# Each Shapley value averages the change over all orders of revealing the
# regions. The nine values sum to the change from the blurred to the original image.
#
# Locate the regions on the overlay. Read values on the opaque map because
# the underlying photograph changes the overlay colors.

fig, (overlay, values) = plt.subplots(1, 2, figsize=(7.5, 3.6), layout="constrained")
contributions.plot_region_attribution(
    regions, image=image, show_region_ids=True, ax=overlay, colorbar=False, show=False
)
contributions.plot_region_attribution(
    regions, show_region_ids=True, ax=values, colorbar_label="Change in EU (nats)", show=False
)
overlay.set_title("Image overlay")
values.set_title("Shapley values")
plt.show()

# %%
# How does one region change the effect of another?
# -------------------------------------------------
# Region 3 has a small Shapley value, but its effect changes sign. Revealing
# it raises EU by 0.036 nats on average when the nose (6) is blurred and
# lowers it by 0.060 when the nose is visible. The pairwise Shapley interaction
# index (SII) is the difference, -0.096 nats. These averages give equal weight
# to each possible number of other visible regions. Pairs have their own
# scale and should not be added to the Shapley values.
#
# Use ``overlay_alpha=0`` to keep just the IDs and outlines on the photo.
# Each pair appears twice in the symmetric matrix. Gray marks the unused diagonal.

fig, (photo, pairs) = plt.subplots(1, 2, figsize=(7.5, 3.6), layout="constrained")
contributions.plot_region_attribution(
    regions,
    image=image,
    overlay_alpha=0,
    show_region_ids=True,
    ax=photo,
    colorbar=False,
    show=False,
)
interactions.plot_interaction_heatmap(ax=pairs, colorbar_label="Interaction (nats)", show=False)
photo.set_title("Region IDs")
pairs.set_title("Pairwise SII for EU")
plt.show()
