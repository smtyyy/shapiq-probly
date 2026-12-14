# Joint detection of dogs and guitars

The [notebook](multilabel_image_uncertainty.ipynb) evaluates two marginal predictions and a
simultaneous decision. A three-head probly ensemble and MC dropout on its first head use the
same frozen ViT image features and the same test images.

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
records the split IDs and joint manifest hash. The ViT processor resizes inputs to 384 by 384.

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
  prediction method, including disagreement among heads that share a backbone.
- The joint test uses two fixed validation thresholds. Its four states are neither, dog only,
  guitar only, and both. Each class's confidence interval concerns the simultaneous yes decision
  within that stratum. Wilson intervals summarize the within-state rates for the curated
  scenes. Differences between methods are descriptive paired outcomes on these same scenes.
  The curated state counts describe the diagnostic set.

The model and representation follow the [probly Getting Started guide](https://pwhofman.github.io/probly/latest/getting_started.html)
and [MC dropout example](https://pwhofman.github.io/probly/latest/auto_examples/transformation/plot_dropout.html).

## Observed pilot

On the quota-sampled official test, ensemble average precision was 0.982 for Dog and 0.969 for
Guitar. In the separate 120-image joint test the ensemble detected both labels in 9 of 30
both-positive scenes (95% Wilson interval 17–48%). MC dropout detected both in 11 of 30 (22–54%).
It also predicted both in 6 of 30 dog-only scenes, compared with 1 of 30 for the ensemble.
The notebook reports the full four-state confusion matrices and test-label counts.

## Outputs

The notebook records the split and selection, validation thresholds, held-out proper scores,
joint detection tables and predictions, MC stability and confusion matrices.

## Optional checks

```sh
.venv/bin/ruff check experiments/multilabel_image_uncertainty
.venv/bin/ruff format --check experiments/multilabel_image_uncertainty
.venv/bin/ty check experiments/multilabel_image_uncertainty/*.py \
  experiments/multilabel_image_uncertainty/*.ipynb
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg \
  .venv/bin/pytest experiments/multilabel_image_uncertainty/tests
```

The source notebook has no persisted outputs or uploaded images.
