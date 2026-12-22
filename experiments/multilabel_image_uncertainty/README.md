# Dog and guitar: regional explanations of label uncertainty

The [notebook](multilabel_image_uncertainty.ipynb) uses probly to quantify the uncertainty of two
Bernoulli predictions and shapiq to explain each scalar score. Both labels can be present in one
image. It shows which regions change the two scores in the AI-generated Garage Solo image and
compares the predictions with performance on real photographs.

## Run

Follow the [project setup](../../.github/CONTRIBUTING.md) in this worktree and use its Python 3.12
kernel. The locked environment includes probly, NumPy, pandas, scikit-learn, PyTorch, Transformers,
Pillow, Matplotlib, and the Jupyter tools.

```sh
uv run --no-project --python 3.12 python build_tools/dev.py setup
uv run --no-sync jupyter lab
```

Open the notebook and execute the cells in order. A fresh run fetches the listed public
annotations, selected images, and the pinned ViT checkpoint. Allow several GB of space, plus
network and inference time, which varies from minutes on an accelerator to hours on CPU. Torch
uses float32 for image features, CPU for fitting and MC dropout, and auto-selects CUDA, Apple MPS,
or CPU for ViT inference. The notebook records the readiness check, actual device, batch size,
dtype, and threads. Change `Config(feature_device="cpu", feature_batch_size=4)` for a smaller
explicit run. Existing thread environment settings apply. Set `HF_HOME` to an existing model
cache to reuse it.

Downloads, feature and model caches, rendered notebooks, and analysis exports stay in the
ignored `data/`, `models/`, and `outputs/` directories. The notebook hashes the image files and
records the split IDs and joint manifest hash. The Garage Solo image is in this experiment's
`assets/` directory. The ViT processor resizes inputs to 384 by 384.

## Scientific setup

See [data and independent joint test](DATA.md) for the frozen image manifest, per-image credits,
review protocol, source counts, and verified split sizes. The official test metrics describe the
quota-sampled subset of that split. The binary Brier score counts the squared probability
error for presence once. The joint test counts the images for which both thresholds are met,
without assuming independence of the two predictions. The file `detection.json` records the
thresholds, fitted model fingerprint, run settings, and test metrics.

- ViT-B/32 revision
  [d285164d04ed60526ea1b462ba8cc7afbe53a31b](https://huggingface.co/google/vit-base-patch32-384/tree/d285164d04ed60526ea1b462ba8cc7afbe53a31b)
  is frozen. Three small heads with dropout learn the two Open Images labels from known targets.
  Human-verified negatives are distinct from unknown targets. Checkpoint selection and decision
  thresholds use validation only.
- probly's `ensemble` and `representer` expose the fitted heads as categorical samples. Its
  `Sampler` activates trained dropout in the first head. The two outcomes for a label are absent
  and present. The learned scores are marginals. They can sum to more than one
  because both objects can be present in the same scene. TU is entropy of their mean, AU is mean entropy,
  and EU is their difference. Entropies use nats. Scores characterize the model under the selected
  intervention, including disagreement among heads that share a backbone.
- The joint test uses two fixed validation thresholds. Its four states are neither, dog only,
  guitar only, and both. Each class's confidence interval concerns the simultaneous yes decision
  within that stratum. Wilson intervals summarize the within-state rates for the curated
  scenes. Differences between methods are descriptive paired outcomes on these same scenes.
  The curated state counts describe the diagnostic set.
- `ViTRegionEncoder` groups 12 by 12 native patch tokens into a 3 by 3 grid. The exact study uses
  token removal, zero-content tokens with positions, and blur. A separate paired study adds gray on the same
  preselected masks. Use e.g. `Config(modes=("mask",))` to run a single strategy throughout. Blur can preserve coarse information in hidden regions. The paired metrics
  use the full-image labels as a reference and report prediction changes separately.
- `ProblyGame.for_output` exposes one scalar per label and quantity and shares the cached
  quantification across views. `Benchmark(game)` computes exact SV and order-two k-SII and compares
  the approximators on these cached games. Approximation error and wall time are separate from
  model uncertainty and feature extraction time. Pair error counts each unordered pair once.
- Each target has individual games for the presence probability and the entropy of each head or
  fixed Dropout draw. The same seed, one row at a time, and constant random-number consumption
  preserve draw identity. Exact member explanations are aligned by term and checked against the
  aggregate P and AU baselines, SV and k-SII. Member plots show raw values, mean and observed
  standard deviation (divisor n) for all regions and three pairs chosen by maximum spread across
  methods per measure. This spread describes the finite sample and is not a confidence interval.
- The own-image cell shows the actual ViT input and the original ImageNet Top 5 probabilities.
  Set `own_image_path` to a local image, `own_class_id` to a class ID to explain, and
  `show_own_regions` to control the exact map. Once the encoder is loaded, rerun only the own-image
  cells to explore a different image. The same image can also be evaluated with both trained
  binary heads and their uncertainty explanations. Set `own_label` to 0 for Dog or 1 for Guitar.
  These local results are exported separately to `outputs/own_image/`. Training a different label set requires new verified
  examples and validation. The notebook's joint test is specific to Dog and Guitar.
- In the Section 5 plotting cell, `overlay_region_image` and `show_region_ids_on_maps`
  control how the contribution maps are drawn. The default opaque maps support direct color
  comparisons. Use the overlay to locate contributions on the image and read the quantities
  from the signed scale in the opaque view. Change these settings and rerun the plotting
  cells to view the same explanations. The numbered reference also identifies the rows and
  columns of the pairwise matrices.

The model and representation follow the [probly Getting Started guide](https://pwhofman.github.io/probly/latest/getting_started.html)
and [MC dropout example](https://pwhofman.github.io/probly/latest/auto_examples/transformation/plot_dropout.html).
The scalar views and exact explanations follow [shapiq custom games](https://shapiq.readthedocs.io/en/latest/auto_examples/basics/plot_custom_games.html).
The partial-input measurement is motivated by [Jain et al.](https://arxiv.org/abs/2204.08945).

## Observed pilot

With the default seeds on Apple MPS, the full Garage Solo image scores 0.439 for Dog and
0.972 for Guitar for the ensemble. Dog AU is 0.638 nats and EU is 0.048 nats. The mid-image
guitar body and chest increase Dog EU, while the guitar regions decrease Guitar AU. The notebook
shows the underlying member probabilities and the signed regional scores.

On the quota-sampled official test, ensemble average precision was 0.982 for Dog and 0.969 for
Guitar. In the separate 120-image joint test the ensemble detected both labels in 9 of 30
both-positive scenes (95% Wilson interval 17–48%). MC dropout detected both in 11 of 30 (22–54%).
It also predicted both in 6 of 30 dog-only scenes, compared with 1 of 30 for the ensemble.
The notebook reports the full four-state confusion matrices and test-label counts.

## Outputs

The notebook records the split and selection, validation thresholds, held-out proper scores,
joint detection tables and predictions, MC stability, paired masks and metrics, approximation
results, and all figures. The game `.npz` files carry the input regions, Boolean coalition rows,
label IDs, sample probabilities, and scalar values. The mask ID encodes player zero as the high bit.
Use the explicit IDs to join reordered records to the paired masks. Fields prefixed by `label_0_`
or `label_1_` store the member IDs, raw P and entropy scores, aligned term keys (e.g. `0,1`),
baseline per member, signed contributions, means and finite-sample standard deviations. The own-image game also exports the fixed
ImageNet class ID and its score for each coalition. The native `InteractionValues` JSON files
carry the reference baseline, index, assignments, units, and target metadata.

The run summary identifies the training manifest, fitted heads, model revision, and seeds.
The Garage Solo scene was generated and retouched with ImageGen and is excluded from all
training, validation and test cohorts. The scene was inspired by
[LIME Figure 4](https://arxiv.org/html/1602.04938v3#S3.F4).

## Checks

```sh
.venv/bin/ruff check experiments/multilabel_image_uncertainty
.venv/bin/ruff format --check experiments/multilabel_image_uncertainty
.venv/bin/ty check experiments/multilabel_image_uncertainty/*.py \
  experiments/multilabel_image_uncertainty/*.ipynb
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg \
  .venv/bin/pytest experiments/multilabel_image_uncertainty/tests
```

The source notebook has no persisted outputs or uploaded images.
