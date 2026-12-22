# Oxford Pets: ensembles under two training conditions

The [notebook](oxford_pets_vit_uncertainty.ipynb) compares two training conditions for
probly ensembles on frozen ViT-B/32 features. It fixes a target breed per selected image
using the ensemble trained with all 2,944 training images. The second group uses 20 images
per breed selected from these training images only, with the same validation cohort.

## Run

Start in the feature worktree and follow the repository's [setup guide](../../.github/CONTRIBUTING.md).
Use its Python 3.12 environment with Torch, torchvision, transformers, probly, scikit-learn, pandas,
Matplotlib, Pillow, NumPy, and Jupyter. The locked project setup includes these dependencies.

```bash
uv run --no-project --python 3.12 python build_tools/dev.py setup
uv run --no-sync jupyter lab
```

Open the notebook and execute its cells in order. The single settings cell contains `config = Config()`,
`DATA_ROOT`, and `DOWNLOAD_DATA`. Defaults use three explanation images, twelve other quality images,
auto hardware selection, and batches of sixteen ViT inputs. Optional explicit `DATA_ROOT` reuse reads
an existing public Oxford dataset; otherwise the notebook downloads it into this topic's `data/`.
The notebook sets `HF_HOME` to `models/huggingface/` only if no external `HF_HOME` is already set.

A fresh run needs approximately 0.8 GB of Oxford image archives, 0.35 GB of ViT weights, and space for
unpacked data. It evaluates 3,680 trainval images, the three selected full test images, and a short
backend readiness probe. Depending on the device, allow several minutes to hours.
Matching frozen-feature and head caches make subsequent runs much cheaper.
All generated files remain
in the ignored `data/`, `models/`, and `outputs/` directories. Source notebook outputs stay cleared.

`feature_device="auto"` selects CUDA, Apple MPS, then CPU and checks a real full-batch encoder forward.
Known GPU readiness failures may fall back to CPU only in auto mode, with an explicit reason recorded.
Explicit `cpu`, `mps`, and `cuda:<index>` selections retain their requested semantics. A failure during
later feature extraction propagates. Encoder features use float32, training CPU/float32, and probly
head analysis CPU/float64. Existing thread settings remain effective. Device, precision, batch size,
threads, and feature implementation identity are part of feature-cache provenance.

## Fixed scientific choices

- `google/vit-base-patch32-384`, pinned revision
  `d285164d04ed60526ea1b462ba8cc7afbe53a31b`; canonical 384-by-384 RGB input, native 12-by-12 patches.
- Official Oxford trainval/test IDs; stratified 80/20 train/validation split with seed 0. Test data
  remains independent of training and checkpoint selection.
- Three independently initialized public probly ensemble heads per condition:
  `Dropout(0.5) -> Linear(768, 37)`. Initialization seed 0, training seeds 0/1/2, AdamW, learning rate
  0.001, weight decay 0.0001, batch size 64, at most 30 epochs, patience 5, minimum validation loss.
  Each condition has its own checkpoint cache keyed by ordered training and validation
  identities, targets, feature hashes, initialization, hyperparameters and training implementation.
- Three explanation images selected using labels and seed 0 before fitting; twelve disjoint quality
  images sampled with seed 17. The full ensemble fixes each explanation's target class once.

## Checks

From the repository root, run `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg uv run --no-sync pytest experiments/oxford_pets_vit_uncertainty/tests`.
The offline tests verify device selection, cache reuse, safe replacement, split isolation and
invalidation on target changes. The public dataset and real model weights are required only
for the notebook.
