# Reproduce the image uncertainty study

Run the commands from the repository root in an environment with the games and probly-torch
extras. Use the locked versions for comparisons with the published results. Set a local
`HF_HOME` to reuse the weights of `google/vit-base-patch32-384`. The scripts use CUDA, Apple
MPS or CPU for frozen features and train the heads on CPU. To choose a device explicitly,
pass `--device cpu`, `--device mps` or `--device cuda`.

## Does training coverage change the prediction?

The two arms use the same common training images. The limited arm adds verified Guitar
negatives showing other instruments. The broader arm adds the same number of negatives
showing violins and cellos. The arms share validation data and held-out examples. Each
of three paired seeds fits three new heads per arm using probly subensembles. An unknown
label is never counted as a negative. The report describes these selected groups.

```sh
compute=docs/source/demos/probly/compute
uv run --no-sync python "$compute/coverage_study.py"
```

The first run downloads the public images listed in [the manifest](coverage_inputs.csv)
and the pinned ViT weights. Use `--cache` for an existing cache of images and features.
Each source row includes its checksum, credit, license and original URL. The fixed
[violin photograph](https://www.flickr.com/photos/yandle/308774280) is *Violin 2* by
Yandle ([CC BY 2.0](https://creativecommons.org/licenses/by/2.0/)). The model input is
resized to 384 × 384 pixels. The script checks it against [the displayed image](../assets/violin.png)
and reserves it for the hard test split.

The local `results/` directory holds the heads, `study.json` and `coverage.npz`. The latter
records all 512 region subsets for the first paired seed. Compare the test metrics by
seed and condition with [the published report](../assets/coverage-study.json). The reports
also identify the input manifest and prediction archive by SHA-256. A fresh run on
another backend may yield different floating-point results. To keep an earlier run,
pass a separate `--output` directory.
