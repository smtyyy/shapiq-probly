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

## Fit four independent label predictions per head

Use one working directory per fit. Keep local results, caches, downloaded images and
weights out of Git. The canonical images and their credits are in [the scene
configuration](scenes.toml) and the coverage report. The training code excludes these
images by source and perceptual hash, including in a replay of a prepared split.

```sh
compute=docs/source/demos/probly/compute
run_dir="$compute/results"
uv run --no-sync python "$compute/train_heads.py" --output "$run_dir"
```

This step can download several GB of Open Images annotations, metadata and images.
Use `--annotations` for an existing annotation cache and `--reuse-images` for another
cache organized as `SPLIT/ID.jpg`. Use `--prepared-data PATH/TO/training-data.json` to
repeat a saved selection with its original images. The selection step checks image
IDs, source URLs, original checksums and near duplicates across splits. Unknown
targets are masked in both training and evaluation. Each of three independently
initialized heads is selected by validation log loss. The held-out report covers
the ensemble and MC dropout on the first trained head.

The script writes `heads-four-label.pt`, `training-data.json` and `training-report.json`.
Compare the report with [the published metrics and IDs](../assets/training.json).
If the model fingerprint or training manifest changed, copy `scenes.toml` to the new
working directory. Set `encoder.headFingerprint` and `encoder.dataManifestSha256`
from `head_fingerprint` and `training_manifest_sha256` in the report. Use that copy as
the configuration for all subsequent steps.

## Record per-member predictions

```sh
config="$compute/scenes.toml"
uv run --no-sync python "$compute/capture.py" \
  --heads "$run_dir/heads-four-label.pt" --config "$config" --output "$run_dir" \
  --gallery-directory "$run_dir/gallery"
```

For a quick check, add `--scene garage --layout grid` and compare the resulting
`gallery/garage_solo_predictions.npz` and provenance with the gallery inputs under
`examples/applications/data/`. For a full run omit both filters. The 12 named regions
per scene group native tokens according to `scenes.toml`. A hidden token is removed
before attention. The empty coalition keeps the class token. For the 36-player Garage
game the script records the union of the seeded KernelSHAP and KernelSHAP-IQ queries
and the four example masks. It reuses ViT features for all labels and samples. Use
`--feature-dir` to point to a compatible feature cache and `--features-only` without
`--heads` or `--gallery-directory` to populate it ahead of training.

The archives store Boolean rows ordered by coalition ID with region 0 as the high bit.
Probabilities have axes (member or dropout draw, row, label) in the order Dog, Guitar,
Hat and Lamp. The ensemble evaluates three trained heads. The 32 dropout draws reuse
the trained first head and the same random seed for each input.

## Build and check the browser files

Sphinx copies the [published browser assets](../assets/) without running the training
or packing scripts. A fresh checkout is enough to view the static demo. Repacking the
exact published numbers requires the original unrounded local predictions. Scores
and map values retain their full precision so the browser can subtract scores
before rounding a difference. Member probabilities are stored to seven decimal
places for display only (five decimal places in percent). For the fine grid only
the four saved inputs are displayed alongside the estimated global explanations.

Keep all four `*-parts.npz` files, `garage-fine.npz`, `study.json` and `coverage.npz`
from the preceding steps together in `results/`. To replay the original results with
the published gallery archive, training profile and configuration, run
`uv run --no-sync python docs/source/demos/probly/compute/pack.py`. For a fresh fit,
use the matching gallery, configuration and training files from the same run.

```sh
uv run --no-sync python "$compute/pack.py" \
  --config "$config" --results "$run_dir" --assets "$run_dir/web" \
  --gallery "$run_dir/gallery/garage_solo_predictions.npz" \
  --training-report "$run_dir/training-report.json" \
  --training-inputs "$run_dir/training-data.json"
```

The packer checks label order, model identity, the manifest, held-out metrics,
coalitions, entropy decomposition and explanation sums. It records SHA-256 hashes
of the quantitative inputs in `predictions.json` and of browser files in `data.js`.
The browser checks the saved layouts, coverage report and scene images against
these digests when fetching them. A mismatched file prompts a retry. Deploy the
assets together so a page never combines a new image with an old explanation.
Compare the staged files in `results/web/` with `assets/` before copying a complete
new set there. Update the gallery, scene configuration, metrics in the prose and any
questions affected by changed model outputs together. Keep the scripts and stylesheet
in `assets/`. Verify the rendered pages with the project documentation build.

Check rounding near a display boundary after repacking. With the published Garage
Solo ensemble, compare Dog on regions 3 and 4 (A) with regions 0, 1, 2, 6 and 8 (B).
The change is +31.56 percentage points. For Lamp with MC dropout and named regions
0, 1, 2, 3, 5 and 9 visible, EU is 0.0136 nats. Premature rounding of the archived
scores changes the last digit in both cases. Review these examples after a new fit.

### Check the built explorer

On the home page and the demo page, try the following with a mouse, a keyboard and
a narrow touch viewport. Keep the console open to catch loading or rendering errors.

- From the full image, open **Input options** and toggle region 0 twice. The first
  activation must hide exactly that region. The second restores the original values.
  Repeat on the image and in the training comparison. Moving focus alone keeps the input.
- In **Image and layout**, choose **Guitarist on a park bench**. Follow a link to
  another page and use the browser's Back button. The browser may preserve the
  page or load a fresh game. In either case, check that the image and region
  selectors match the picture, numbered regions and scores. Repeat with
  **Named image regions** on Garage Solo and check Forward and Reload too.
- At 390 CSS pixels wide, open and close **Image and layout** by tapping the same
  spot twice. The object buttons, model selector and reset button should stay
  in place. Check the Hat shortcut on the home page and repeat on a wide screen.
- At 320 CSS pixels wide, select the named regions on Garage Solo. Tap just inside
  the right edge of the **0** badge. It should toggle the lamp, even where the
  badge covers a corner of the hat. On the map the same tap should inspect the
  lamp and leave the input unchanged. Repeat with double text size.
- Hover over a bottom region and move to its preview. It should stay visible.
  Press Escape to dismiss it without changing the selection. Move from a region
  to a numbered button and check that the buttons stay in place. Try pairs too.
- Increase text spacing in a narrow window. Both endpoints and the zero label
  must stay legible within the color scale. Double the text size and check that
  each score fits on one line and still has the right column heading.
- With the local model and enlarged text, toggle a two-digit region in the 6×6
  grid. Let the request finish, then tap the same spot. Check that the input
  returns to its starting state. Repeat on the image and in an A/B comparison.
- Close **Prediction details**, switch from Dog to Lamp, then reopen the panel. The
  first visible frame must already show Lamp. In MC dropout mode, check the 32 dots
  against the list, especially when many predictions are near the same endpoint.
- Open the Hat comparison and edit B. The guidance must disappear while A stays
  fixed. Restore B, then exit with B active. The explorer should keep that input.
  A new comparison should start with zero differences.
- On a narrow screen, open the AU question and press **P** twice at the same
  screen position. The second press should still hit **P**. Both the selected
  measure and the signed map value should stay visible as the question closes.
- On the demo page, open the guitar pair question. Use the four unrounded
  probabilities in the named-region data to check the local comparison. With
  the current fit, regions 5 and 6 alone give +51.99 percentage points. Using
  the four displayed percentages instead gives +52.10. Check that the rounding
  explanation stays with the calculation after leaving the guide. Changing
  another visible region must update the context while the global k-SII map
  stays fixed.
- Block an image or layout request, then switch to that scene. Verify that no
  previous result remains, unblock the request and activate **Retry loading**
  from the keyboard. Repeat for the coverage report and for a cacheable response
  with the wrong content. Retry should fetch a fresh copy of the rejected file.
- Block the demo's `data.js` before opening the page. Unblock it after the
  automatic retry fails. A single **Retry loading** in either section should
  restore both the explorer and the training comparison.
- Open **Try a question** and **Image and layout** in a short window. Navigate
  to **Reset** with the keyboard and activate it. Focus should remain in view
  when the menus collapse. Check a contrast theme too. The selected label and
  input, probability dots, entropy bars and signed scale should all remain visible.

## Preview new 6×6 inputs locally

Build the documentation with its full example dependencies. Use the same model,
heads and unrounded fine-grid predictions as the published static results.

```sh
uv run --no-sync python build_tools/dev.py docs
uv run --no-sync python docs/source/demos/probly/compute/serve.py --device cpu
```

Open [the local demo](http://127.0.0.1:8795/demos/probly/index.html) and select the 6×6
layout. The server binds to loopback. It advertises the matching layout version in
the response for the measured presets. Only then can the browser request arbitrary
Boolean masks from the local model. The static site offers the measured presets
and global maps without making inference requests.

With **Input options** open, toggle a region outside the presets and inspect the
live status. Once the model responds, the current score should be announced. Switch
to the other input while waiting and check that the late response leaves it selected.

The browser and preview expect version 2 of `data.js`, which includes an image
checksum for each scene. The server checks the built image and layout, model
revision, prediction archive and fitted head fingerprint. It needs the local
files `results/garage-fine.npz` and
`results/heads-four-label.pt`, plus the pinned ViT weights. Use `--html-dir`,
`--snapshot` and `--heads` for alternative locations. If a local file is missing,
restore it from the original run or regenerate a consistent set, publish the
matching assets locally and rebuild the HTML. A newly trained checkpoint may
differ from the original one.

Global Shapley and k-SII maps remain fixed when a user changes the visible input.
The preview reuses measured member predictions for recorded masks, evaluates new
masks with the same seeded sampler and retains up to 512 additional rows in memory.
A local pair contrast evaluates its four masks with the remaining regions fixed.
The browser checks each response against the requested masks and validates the
binary entropy scores against the supplied members before displaying the results.
To test slow responses, throttle the connection and toggle a region in the 6×6
grid twice while comparing pairs. The same key should stay under the pointer.
Switch inputs before a response arrives, then verify that the displayed values
belong to the current input. A failed response should allow a retry.
Hold back a response for more than 60 seconds with B active. The timeout should
explain how to retry and leave A unchanged. Release the response and activate
**Retry evaluation** with Enter. Only the successful retry should populate B.
In a short window, check that the page header leaves the focused progress
message and the updated result heading visible throughout the retry.
