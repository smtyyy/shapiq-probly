# Oxford Pets with VGG16 and probly

The [notebook](oxford_pets_uncertainty.ipynb) compares two ensembles of three independently
initialized heads. Both share frozen VGG16 features and the same validation split. One sees the
full training split and the other sees 20 examples per breed.

## Run

Use the feature worktree's Python 3.12 environment and follow the repository
[contributor setup](../../.github/CONTRIBUTING.md). The setup helper installs the development
environment and optional extras, including the pinned `probly` source, Torch, torchvision,
scikit-learn, scikit-image, Pillow, Matplotlib, NumPy, and Jupyter. No installation runs inside
the notebook.
The experiment uses the official `pwhofman/probly` revision pinned in
[pyproject.toml](../../pyproject.toml).

```bash
uv run --no-project --python 3.12 python build_tools/dev.py setup
uv run --no-sync jupyter lab
```

Open this notebook with the worktree's `.venv` kernel. Execute cells in order. A fresh run downloads
about 0.8 GB of Oxford-IIIT Pet image archives and 0.5 GB of ImageNet VGG16 weights. Extracting
features for all 7,349 original images can take minutes to
hours depending on hardware. Allow several GB for unpacked data, weights, and feature caches.
Only six small classifier heads are trained; VGG is frozen throughout.

- With `Config(feature_device="auto")`, the notebook tries CUDA, then Apple MPS, then CPU.
  It checks availability and a real encoder forward pass,
  without a performance benchmark. Explicit `"cpu"`, `"mps"`, and `"cuda:0"` choices remain
  available. Recognized backend-initialization failures in automatic mode fall back to CPU with
  an explanation; explicit requests fail clearly instead of silently selecting another device.
- Frozen extraction keeps float32 and an overridable batch size of four. The notebook reports
  available backends, requested and selected devices, dtypes, and CPU threads. Existing thread
  settings are respected. Training and uncertainty calculations use CPU; inference uses float64
  head outputs. Different feature devices can produce small numerical differences.
- `DOWNLOAD_DATA`: whether torchvision may download missing Oxford data. VGG weights are downloaded
  when absent from its selected cache.
- `DATA_ROOT` and `WEIGHTS_ROOT`: optional explicit local data and Torch Hub cache roots. Defaults
  are this topic's `data/` and `models/torch_hub/`. Loading VGG restores the previous Torch Hub
  cache path afterward.
- `EXTERNAL_FEATURES`: optional explicit `{"trainval": Path(...), "test": Path(...)}` frozen-feature
  files. This acceleration accepts the original Oxford tensor format only after checking image
  identities, classes, weights, preprocessing, labels, shapes, and finite float32 values. Their manifests
  and tensor digests are recorded in the result provenance. No external feature file is required.


## Training and validation

The [Oxford-IIIT Pet dataset](https://www.robots.ox.ac.uk/~vgg/data/pets/) supplies 37 breeds.
We split the official training and validation pool 80:20 with stratification by breed and seed 0.
The test features are cached separately and do not influence training or validation.

VGG16 with fixed `IMAGENET1K_V1` weights yields 4,096 features after its final classifier is removed.
The weights' resize, 224-by-224 center crop, and normalization are used without random augmentation.
All backbone layers remain frozen and in evaluation mode.

Public probly `subensemble(..., reset_params=True)` initializes three independent
`Dropout(0.5) -> Linear(4096, 37)` heads with initialization seed 0. CPU training seeds 0, 1, and 2
control head dropout and minibatch order. Each head uses AdamW, learning rate 0.001, weight decay
0.0001, batch size 64, at most 30 epochs, and patience 5. The lowest validation cross-entropy selects
its checkpoint. The second condition uses 20 images per breed sampled from training only with
subset seed 10; it retains the same validation split and settings.

The notebook stores validation accuracy, mean log loss in nats, and the multiclass Brier score
in `outputs/validation.json`. These metrics evaluate the ensemble mean on the same examples used
for checkpoint selection. They do not measure performance on an independent test sample.


The equivalent head ensemble runs on the cached features. Its public probly representer and
`categorical_from_mean` provide the mean class probabilities for the three probly losses.
The Brier score sums squared residuals over all 37 classes. Accuracy is one minus zero-one loss.
The [Torch cache](../_shared/torch_cache.py) stores tensors and fitted heads separately. The
notebook records the selected epochs, runtime, seeds, and package versions. Model checkpoints,
datasets and reports stay in the local `models/`, `data/`, and `outputs/` directories.

## Optional checks

From the repository root, run `uv run --no-sync pytest experiments/oxford_pets_uncertainty/tests`
for offline CPU checks of backends, artifacts, and validation metrics.
