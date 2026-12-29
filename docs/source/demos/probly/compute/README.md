# Background colour and predictive uncertainty

The interactive example on the Demos page selects values from
`../assets/data.js`. The browser never trains a model or estimates a missing
coalition. Keep the two generated portraits, the static data, the card screenshot
and the numerical examples in the page together.

## Check the stored results

From the repository root, with NumPy installed, run

```sh
python docs/source/demos/probly/compute/verify.py
```

The check binds the two image digests, the target, training conditions, input order
and head order to the reference fit. Each per-condition digest covers the five
rows of four dog probabilities rounded to eight decimals. The numerical checks
use the original precision. They recompute the binary entropies, both Shapley
values and the mixed difference from the predictions alone. A deliberate new fit
requires reviewing the ordered probabilities, the control results, the page and
the reference fingerprints together.

## Reproduce the models

1. Install the locked games and probly extras with
   `uv sync --locked --python 3.13 --no-dev --extra games --extra probly`.
   The reference run used Python 3.13, probly 0.9.1, PyTorch 2.9.1,
   Transformers 5.3.0 and scikit-learn 1.9.1.
2. Extract [Oxford-IIIT Pet](https://www.robots.ox.ac.uk/~vgg/data/pets/) into
   a directory with `images/`, `annotations/trimaps/`, `annotations/trainval.txt`
   and `annotations/test.txt`.
3. Download the [ViT-B/32 checkpoint](https://huggingface.co/google/vit-base-patch32-384/tree/d285164d04ed60526ea1b462ba8cc7afbe53a31b)
   with its configuration, processor configuration and safetensors weights.
4. Set `PETS` and `MODEL` to those directories. To keep the reviewed data intact,
   first write the candidate outside the source tree.

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
uv run --no-sync python docs/source/demos/probly/compute/compute.py \
    --pets "$PETS" --model "$MODEL" --output /tmp/colour-candidate.js
uv run --no-sync python docs/source/demos/probly/compute/verify.py /tmp/colour-candidate.js
```

The candidate path must be new. Compare the printed controls with the page
and review the numerical checks before replacing any asset. The feature
extractor discards the pretrained classification head. Its unused weights may appear in the model
loading report. The fitted coefficients and rounding can vary across platforms.

## Design

The official lists and NumPy seed 42 determine the images. We draw 100 training
images per class, reserve 40 test images per class used previously for exploration
and draw 50 further test images per class for the paired control. Only background
pixels (trimap label 2) change. The two illustrative WebP portraits are synthetic,
with transparency. They are composited onto yellow (`#eeab2f`) and blue
(`#2588dd`) before encoding. Neither is used in training or the paired control.

Each disjoint group contains 20 cats and 20 dogs. In each class the first 10, 18
or 20 follow the training pattern and the rest use the opposite colour.
The frozen backbone is shared. Each head fits logistic regression on 40 examples.
The same probly representer supplies each head's class distribution for the
portrait game and for the paired controls. Both classify an image as a dog when
the mean dog probability is at least 0.5.
The exploratory comparison included the final class token and mean patch vectors
from blocks 6, 9 and 12. Block 9 was deliberately selected for a visible colour
effect. The final class token at 100% is a sensitivity check. The script prints
correct counts in the two colour assignments, class changes and common errors
for the reversed assignment. See the page for the interpretation and limits.

The portrait bit is the high bit, the background bit the low bit. Each game
uses cat on yellow, cat on blue, dog on yellow and dog on blue in that order.
The head IDs follow the fixed training groups. The class order is cat, dog.
Keep probabilities on the 0–1 scale for differences and use nats for entropies.
The browser reports individual entropy contributions separately from ensemble EU.

For a new screenshot, follow the framing instructions in the
[demo guide](../../README.md). Capture the default light view at 770 CSS pixels
inside the 976 by 626 frame at a device scale factor of two.
