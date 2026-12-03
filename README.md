# qupath-training-corpus

[![tests](https://github.com/ghaneberg/qupath-training-corpus/actions/workflows/tests.yml/badge.svg)](https://github.com/ghaneberg/qupath-training-corpus/actions/workflows/tests.yml)
![license: MIT](https://img.shields.io/badge/license-MIT-blue.svg)
![python: 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)

Turn **QuPath polygon annotations + slide images** into aligned
**image / label-map training pairs** for fine-tuning segmentation models
(U-Net, nnU-Net, Cellpose, SAM, ...). Any class names, any number of classes.

```
your slide + QuPath GeoJSON export   ──►   images/slide.png   (RGB)
                                           labels/slide.png   (uint8: 0 = background, 1..K = your classes)
```

## Try it in 5 minutes (no data of your own needed)

Requires Python 3.10+ and git. Copy-paste:

```bash
git clone https://github.com/ghaneberg/qupath-training-corpus
cd qupath-training-corpus
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install .
```

**1. Run the shipped example** (one tiny synthetic slide + its QuPath GeoJSON,
in [`examples/`](examples/)):

```bash
qupath-corpus --json-dir examples/annotations --image-dir examples/images --out my_corpus --classes PCT DCT --source-um-px 0.25
```

Expected output:

```
example_slide:   14 profiles  PCT    7  DCT    7  [manual]  400x300 @ 0.25 um/px -> 100x75 @ 1 um/px

1 slides -> my_corpus
14 labelled profiles: PCT 7 (50.0%)  DCT 7 (50.0%)
```

and the pair `my_corpus/images/example_slide.png` +
`my_corpus/labels/example_slide.png`. (The label PNG looks black in an image
viewer because its pixel values are 0, 1, 2. That's expected.)

**2. Or generate a bigger synthetic set and build it in one step:**

```bash
qupath-corpus-demo --n-slides 3
```

This writes fake slides and QuPath GeoJSON files to
`demo-data/output/raw_images/` and `demo-data/output/annotations/`, then builds
`demo-data/output/corpus/{images,labels}/`. Everything is synthetic; no real
histology ships with this repo.

## Use it on your own slides

**1. Export from QuPath.** Select your annotations, then *File → Export objects
as GeoJSON*. Save one file per slide, named after the slide, e.g.
`case12.geojson` for `case12.svs`.

**2. Put the files in two folders:**

```
annotations/case12.geojson     images/case12.svs
annotations/case13.geojson     images/case13.svs
```

**3. Run:**

```bash
qupath-corpus \
  --json-dir  annotations \
  --image-dir images \
  --out       corpus \
  --classes   Tumor Stroma Necrosis \
  --source-um-px 0.25 \
  --target-um-px 1.0
```

- `--classes`: the class names exactly as they appear in QuPath (matching is
  case-insensitive). The order sets the label values: `Tumor`=1, `Stroma`=2,
  `Necrosis`=3, background=0.
- `--source-um-px`: the pixel size of your images in µm (QuPath shows it as
  *Pixel width* in the *Image* tab). For `.svs`/`.ndpi`/... it's read from the
  slide's metadata when you leave it out. For plain `.png`/`.jpg`/`.tif` there's
  no metadata, so **set it**. Otherwise 0.27 is assumed, and a note is printed.
- `--target-um-px`: the resolution you want to train at. Images are resized
  with area averaging. Labels use nearest-neighbour, so class values stay exact.
  To keep native resolution, set it equal to `--source-um-px`.
- `--skip-unknown`: by default, a slide that contains any polygon whose class
  isn't in `--classes` (including unclassified polygons) is skipped, and the
  log names the labels it found. Pass this flag to drop just those polygons and
  keep the slide. Dropped polygons become background (0) in the label map, so
  only use it when unlabelled regions really are background.
- Run `qupath-corpus --help` for every option.

### Install options

| Command | Adds | Needed for |
|---|---|---|
| `pip install .` | numpy, opencv-python-headless, pillow | `.png` / `.jpg` / `.tif` images |
| `pip install ".[svs]"` | openslide-python | `.svs`, `.ndpi`, `.mrxs`, `.qptiff`, `.tiff` whole-slide files. Also needs the OpenSlide C library: `pip install openslide-bin` (Linux/macOS/Windows wheels), `conda install -c conda-forge openslide`, or `apt install libopenslide0` |
| `pip install ".[classifier]"` | torch, timm | the optional CNN pseudo-labeller (below) |

No clone needed:
`pip install "qupath-corpus-builder @ git+https://github.com/ghaneberg/qupath-training-corpus"`.
The pip package is named **`qupath-corpus-builder`**. It isn't on PyPI.

### Input formats

Auto-detected per file:

- **QuPath GeoJSON** (recommended): a `FeatureCollection` or a bare list of
  Features. `Polygon` and `MultiPolygon` geometries are rasterized using their
  outer boundary; the class comes from `properties.classification.name`. Points
  and lines are ignored.
- **Legacy element list** (`{"annotation": {"elements": [{"points": ...,
  "label": {"value": ...}}]}}`): the format the original pipeline used.

**How annotations are paired with images:** each annotation file
`<name>.geojson` / `<name>.json` is matched to the image with the same `<name>`.
`case12.svs.geojson` also pairs with `case12.svs`.
If there isn't one, the numbered convention is tried: `anything_<N>.json`
pairs with the image `<N>_anything.*`, and the output is named `slide<NNN>`.

### Output

```
corpus/
  images/<name>.png    # RGB at --target-um-px
  labels/<name>.png    # uint8, same size: 0 = background, 1..K = --classes order
```

Slides already present in `--out` are skipped. Pass `--force` to rebuild them.
The command exits non-zero if nothing could be built.

## Optional CNN pseudo-labeller

Some slides have polygons drawn but no classes assigned. For those,
`--classifier model.pth` assigns one of **two** classes per polygon using a
4-channel (RGB + mask) `efficientnet_b0`. The checkpoint must be a
`timm.create_model('efficientnet_b0', in_chans=4, num_classes=2)` state dict.
This needs the `[classifier]` extra and your own trained checkpoint; the repo
ships no weights.

## Limitations

- **Images must be on the pixel grid the annotations were drawn on.** QuPath
  stores coordinates in full-resolution (level-0) pixels. Give the tool the
  original slide file, not a downsampled or cropped export of it. Otherwise the
  labels will be shifted or scaled with no error. (Whole-slide files are read
  from the pyramid level nearest `--target-um-px`, and the coordinates are
  rescaled for you. A 40× slide built at 1 µm/px never needs to fit in memory at
  full resolution.)
- Plain `.png`/`.jpg`/`.tif` images are always loaded at full resolution.
- The `--classifier` path reads slides at full resolution, because the CNN works
  on level-0 patches.
- Polygon holes (GeoJSON inner rings) are filled, not cut out.
- Polygons are rasterized in file order, so where two overlap, the later one
  wins.

## Why this exists

Built in a medical-physics research pipeline (mini-pig renal-cortex tubule
PCT/DCT segmentation) to rescue 199 slides of hand-drawn annotations that were
sitting in QuPath instead of in a training set.

Measured on annotated mini-pig kidney slides, pre-trained H&E models missed
~18% of tubules even at IoU 0.3, and recall fell 82% → 51% between IoU 0.3 and
0.7 — the annotation boundary style differed enough that only training on the
corpus fixed it. Slides 1–3 carried manual PCT/DCT labels; the rest were
pseudo-labelled by a classifier validated on a held-out slide (96% balanced
accuracy, 98% DCT recall), with hand-drawn polygons throughout. That strategy
is exactly what this tool automates for your data.

## Development

```bash
pip install -e ".[test]"
pytest
```

## License

MIT. Part of the author's PhD research (University of Florida Medical Physics).
Issues and pull requests welcome.
