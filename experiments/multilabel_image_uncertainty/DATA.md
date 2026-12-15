# Data and independent joint test

`Dog` (`/m/0bt9lr`) and `Guitar` (`/m/0342h`) are the two Open Images targets, in that
order. The joint test includes visible acoustic, electric, bass, and resonator guitars.
Accordions, banjos, keytars, closed instrument cases, and depictions are useful controls.

## Official splits

`data.py` downloads the dense boxable human labels for the official training split,
the V7 human labels for validation and test, and the per-split source and license
metadata. It only downloads pixels for selected IDs from the official CVDF-hosted
bucket. Human confirmations and rejections are `1` and `0`. Absent or contradictory
annotations are `-1` and mask the training loss. Confirmed negatives can be accompanied
by a verified confounder such as a fox, teddy bear, toy, violin, cello, banjo, drum, or
harp. The sampler uses a stable seed-dependent SHA-256 rank separately for each label
state and reserves at least 100 hard-negative candidates per label in training before
deduplication. [Open Images V7 download and image-label format](https://storage.googleapis.com/openimages/web/download_v7.html)

| Split | Images | Dog positive | Dog negative | Guitar positive | Guitar negative |
| --- | ---: | ---: | ---: | ---: | ---: |
| Train | 1,800 | 452 | 451 | 450 | 450 |
| Validation | 320 | 80 | 80 | 80 | 80 |
| Test | 320 | 80 | 80 | 80 | 80 |

These counts come from the default seed 0 after reserving the joint test. One source
photo may have known values in both columns. The local split manifests preserve
stable row order, image and scene IDs, original URLs, attribution, and label values. The
observed training sample includes 100 Dog and 106 Guitar hard negatives.

## Joint test curation

The supplementary test has 120 real photographs, with 30 distinct scenes each for
neither, dog only, guitar only, and both. We froze the test membership before fitting.
The checked-in [manifest](joint_test.csv) records the exact downloaded variant,
original author, licensing link, orientation, evidence source, and visual label
rationale. SHA-256 `d3e7903a98df9a72f37a33640dda35cae7e6d87f312cc980121c6465e7310616`
identifies this manifest. The pictures are downloaded into the local data cache.

Candidate discovery combined official Open Images labels and Flickr metadata, human
Localized Narratives descriptions, and Creative Commons searches in Openverse and
Wikimedia Commons. The full official Open Images test labels yielded two images with
both verified positives. LVIS added six annotation-level positive candidates to the
initial search. Descriptions and search hits were used
as leads. We viewed the downloaded variants and checked both physical objects in
frame. A second visual pass focused on the joint positives and ambiguous pairs. The
manifest records original annotations when used and the decision for each image.
One photograph represents each identified subject-and-setting series. [Localized Narratives](https://google.github.io/localized-narratives/) · [Openverse](https://openverse.org/) · [Wikimedia Commons](https://commons.wikimedia.org/wiki/Category:Dogs_with_musical_instruments) · [LVIS](https://www.lvisdataset.org/dataset)

Street performers, indoor scenes, and public events occur in the case and control
groups. Controls include animals with other instruments and music venues without
a visible guitar. Some positive objects are partly visible. The final review used
the entire upright image resized to a square for model input. The measurements
characterize performance on this selected diagnostic set.

The loader checks the four scene counts and compares normalized original photo
links, scene IDs, and a 64-bit perceptual image fingerprint. A Hamming distance of
four or less triggers duplicate handling. Joint test records take precedence, then
the official test and validation splits, then training. Train- or test-pool source
images added to the supplementary test are reserved before split sampling. These
checks catch exact and close copies within the inspected data. Event-level grouping
relies on recognized subjects, settings, and the available source metadata.
