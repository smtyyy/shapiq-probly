# Reproduce the Garage Solo uncertainty demo

Run the commands from the repository root with the locked games and probly-torch extras.
Viewing the published demo requires only the static documentation. The scripts below are for
reproducing the underlying fit, predictions and explanations. The demo has no model server.

## Fit three heads for four presence questions

The original [Garage Solo image](garage_solo.png) was generated with ImageGen. The canonical
[model input](../assets/garage.png) is a bilinear resize to 384 × 384 pixels. Neither image
is a training example. The [configuration](scenes.toml) preserves the original held-out source
URLs and 64-bit difference hashes. Training rejects matches by source or within four hash bits
as well as repeated image IDs and original checksums, including when replaying a prepared split.

```sh
compute=docs/source/demos/probly/compute
run_dir="$compute/results"
uv run --no-sync python "$compute/train_heads.py" --output "$run_dir"
```

This step may download several GB of Open Images annotations, metadata and images plus the
pinned ViT-B/32 weights. Reuse an existing model cache with `HF_HOME`. Use `--annotations` for
a local annotation cache, `--reuse-images` for a directory with `SPLIT/ID.jpg`, or
`--prepared-data PATH/TO/training-data.json` for a saved split with the original images.
Keep downloaded data and checkpoints in ignored local directories. The frozen encoder uses
CUDA, Apple MPS or CPU. Pass `--device cpu`, `--device mps` or `--device cuda` to override.

Three independently initialized heads share the frozen features. Each head fits four binary
outputs. Unknown labels are masked during training and evaluation. Validation log loss selects
the checkpoint for each head. The [test profile](../assets/training.json) records held-out
metrics, split IDs and versions. The quota sample does not estimate label prevalence.

The script writes `heads-four-label.pt`, `training-data.json` and `training-report.json`.
If the fit changed, copy `scenes.toml` to your run directory and update `encoder.headFingerprint`
and `encoder.dataManifestSha256` from the training report. Use that configuration consistently.
Numerical results may differ across devices and versions.

## Record every region selection

```sh
config="$compute/scenes.toml"
uv run --no-sync python "$compute/capture.py" \
  --heads "$run_dir/heads-four-label.pt" --config "$config" --output "$run_dir"
```

Each of the 144 native tokens belongs to one named region. Region 0 is the most significant
bit in the 12-bit coalition ID. Only selected patches and the class token enter attention.
The script verifies the canonical image and stores frozen features separately from the heads.
Pass `--features-only` without `--heads` to encode first, or `--feature-dir` to reuse a compatible
cache. Keep a separate output directory for each fit. Recapturing replaces the local archive.

The local `garage-parts.npz` records all 4,096 Boolean masks, four labels, and unrounded
probabilities with axes (member, coalition, label). The three heads keep their order throughout.
For MC dropout, probly samples the first trained head 32 times per singleton input. Fixed
feature shape, a fixed sequence of dropout calls and a restored CPU seed align each draw
across masks. A seed alone cannot ensure this for input-dependent randomness.

## Prepare and check the static assets

```sh
uv run --no-sync python "$compute/pack.py" \
  --config "$config" --results "$run_dir" --assets "$run_dir/web" \
  --training-report "$run_dir/training-report.json" \
  --training-inputs "$run_dir/training-data.json"
```

To repack the original capture with the published profile, omit the last two arguments.
For each target the packer reconstructs a binary probly sample and uses a shared
`ProblyGame` for the four scores and the individual probabilities and entropies. It enumerates
every coalition for exact Shapley values and order-two k-SII. It checks baseline, efficiency,
entropy decomposition, and agreement of the mean individual explanations with P and AU.
`summarize_explanations` supplies the population SD of each term. The arrays for individual
pairs follow the same lexicographic order as the signed pair maps.

Compare the staged files in `web/` with `assets/` before copying a complete set. Keep
`demo.js` and `demo.css`. The [provenance](../assets/predictions.json) identifies the model,
original image, inputs and outputs. The browser checks the image and game against the
digests in `data.js` before displaying either. The JSON file retains unrounded values, with
member probabilities indexed by coalition then member inside each method and label.

Before publishing, update the prose and numerical examples if the underlying model changed.
Check both pages on a wide and narrow screen, using a mouse, keyboard and touch.

- Choose each object and method. Toggle all regions, apply presets and reset. The percentage
  for each independent presence question must match its active input.
- Try each guided comparison. Switch A and B, edit either input and leave the guide. Check
  that the masks and B minus A stay aligned. Changing a label or method clears the guide.
- On the probability and AU maps inspect all individual contributions and their SD. Inspect
  several pairs in both orders. Changes to the visible mask affect local scores, while the
  global explanation stays fixed. The EU and TU views have no per-member explanation.
- For the original ensemble, adding the neck (6) to the body (5) gives a mean probability
  change of +38.26 percentage points for Guitar. With other regions hidden, the local pair
  contrast is +51.99 points. Its global k-SII is −13.84 points. All use unrounded scores.
- Test keyboard focus, touch targets, hover dismissal with Escape and an interrupted asset
  request followed by **Retry loading**. Check signed scales with and without the photo.
