# Oxford Pets: ViT region interventions and uncertainty

The [notebook](oxford_pets_vit_uncertainty.ipynb) compares image-space blur, zero-content patch tokens,
and actual token removal using one frozen ViT-B/32 and three newly fitted Oxford classifier heads.
The two Oxford notebooks share their split and training protocol in [oxford.py](../_shared/oxford.py).
Each notebook runs on its own.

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
unpacked data. It evaluates 3,680 trainval images, the three selected full test images, 4,608 explanation
coalitions, and the separate quality sample. Depending on the device, allow several minutes to hours.
Matching frozen-feature and head caches make subsequent runs much cheaper. All generated files remain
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
- Three independently initialized public probly ensemble heads:
  `Dropout(0.5) -> Linear(768, 37)`. Initialization seed 0, training seeds 0/1/2, AdamW, learning rate
  0.001, weight decay 0.0001, batch size 64, at most 30 epochs, patience 5, minimum validation loss.
  The existing Oxford optimization loop and shared Torch artifact cache are reused.
- Three explanation images selected using labels and seed 0 before fitting; twelve disjoint quality
  images sampled with seed 17. The full ensemble fixes each explanation's target class once.
- Nine patch-aligned players; all 512 subsets per image and strategy. Configurations between two
  and nine players require compatible approximation budgets. The default groups have equal patch
  counts; other grids' visible-region fraction may differ from their visible-patch fraction.
- Blur preserves a coarse version of the image in hidden regions. Zero-content masking preserves
  positional embeddings. Removal drops missing tokens while retaining the original positions of
  visible tokens and the class token. The public `ViTRegionEncoder` implements all three paths.
- Raw P, TU, AU, EU games (`normalize=False`), probability contributions in delta p and entropy in
  nats. probly quantifies member distributions; shapiq provides exact SV and order-two k-SII.

The original checkpoint's ImageNet classifier is intentionally omitted. A loading report mentioning
unused `classifier.weight` and `classifier.bias` describes that expected transition to a feature-only
ViT. The Oxford heads are freshly trained.

## Measurements and interpretation

`Benchmark(game)` supplies each exact reference. `shapiq_benchmark.run` evaluates KernelSHAP/SV and
KernelSHAPIQ/k-SII at budgets 64, 128, 256, and 512 with seeds 0/1/2. Those runtimes query cached
scalar games and therefore measure approximation rather than ViT inference.

The quality sample uses the same seeded subsets across images and strategies: up to three distinct
masks per visible count, with each endpoint included once. NLL and Brier retain the original image's
true class as their reference. L1 distance to the unmasked ensemble teacher measures distribution
drift; it is distinct from KL divergence or a direct missingness criterion. Encoder time covers the
strategy's model computation after image binding; resizing and embeddings prepared during binding
are outside that timer. Reused timings are explicitly marked as historical cached measurements.

TU = AU + EU, its Shapley linearity, efficiency, common full-coalition values, and fixed target classes
are checked. These identities establish consistency, while partial-input metrics describe the model's
response to interventions. The twelve-image study is descriptive. Agreement among three heads sharing
a fixed backbone can coexist with errors; these results alone do not identify a natural causal
explanation or rank intervention methods for a wider population.

## Outputs

- `summary.json`: settings, actual hardware, package and source identities, all split/cohort IDs,
  selected head epochs, head-weight fingerprint, game baselines/full values, and separated timings.
- `games/*.npz`: Boolean coalitions, canonical RGB image, region map, true/fixed target class indices,
  and all P/TU/AU/EU scalar vectors. `interactions/*.json` uses official `InteractionValues` serialization.
- `quality_metrics.csv` and `quality_coalitions.npy`: paired partial-input measurements and exact masks.
- `approximation_benchmark.csv`: all outputs, indices, methods, budgets, seeds, errors, and runtimes.
- `plots/`: library-backed attribution/interaction figures and quality/approximation comparisons.

## Local checks and offline smoke

Experiments opt into checks independently of the package gates. Run from the repository root:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg uv run --no-sync pytest experiments/oxford_pets_vit_uncertainty/tests
uv run --no-sync ruff check experiments/oxford_pets_vit_uncertainty/helpers.py experiments/oxford_pets_vit_uncertainty/reporting.py experiments/oxford_pets_vit_uncertainty/oxford_pets_vit_uncertainty.ipynb
uv run --no-sync ruff format --check experiments/oxford_pets_vit_uncertainty
uv run --no-sync ty check experiments/oxford_pets_vit_uncertainty/helpers.py experiments/oxford_pets_vit_uncertainty/reporting.py experiments/oxford_pets_vit_uncertainty/oxford_pets_vit_uncertainty.ipynb
```

The smoke test uses a real tiny randomly initialized native ViT, freshly trains three tiny heads,
exercises all three interventions, verifies exact games, round-trips official explanation exports,
and checks cache reuse. It downloads no dataset or model. The real notebook is executed explicitly
for its scientific results; keep executed copies under `outputs/` and clear the source before commit.

Sources: [Oxford Pets](https://www.robots.ox.ac.uk/~vgg/data/pets/),
[pinned ViT checkpoint](https://huggingface.co/google/vit-base-patch32-384/tree/d285164d04ed60526ea1b462ba8cc7afbe53a31b),
[probly subensemble example](https://pwhofman.github.io/probly/stable/auto_examples/transformation/plot_subensemble_mnist.html),
[shapiq custom games](https://shapiq.readthedocs.io/en/latest/auto_examples/basics/plot_custom_games.html).
