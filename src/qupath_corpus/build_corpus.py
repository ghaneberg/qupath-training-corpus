"""Build an image/label segmentation training corpus from QuPath annotations.

Pipeline (per slide):
  1. Read the QuPath JSON annotations for the slide (polygon elements).
  2. Render each labelled polygon into a label map (0 = background, 1..K =
     classes in the order given by --classes).
  3. Downsample the raw slide image and the label map to the working
     resolution (--source-um-px / --target-um-px, default 0.27 -> 1.0 um/px).
  4. Write aligned ``slideNNN.png`` (RGB) + label PNG pairs to --out.

Annotation formats accepted (auto-detected per file):
  * QuPath GeoJSON -- what QuPath writes from File > Export objects as GeoJSON
    (a FeatureCollection or a bare list of Features).  Polygon / MultiPolygon
    geometries are used (exterior rings); the class is
    ``properties.classification.name``.
  * Legacy element list (DSA/HistomicsTK-style):
        {"annotation": {"elements": [
            {"points": [[x0,y0,0], ...], "label": {"value": "PCT"},
             "closed": true, "type": "polyline"}, ...
        ]}}

Class names are matched case-insensitively against --classes.

Pairing annotations with images: an annotation file ``<stem>.geojson`` /
``<stem>.json`` pairs with an image of the same stem (``<stem>.svs``,
``<stem>.png``, ...).  Failing that, the numbered convention is used: an
annotation ending ``_<N>.json`` pairs with an image named ``<N>_*``.

Slides whose annotations carry no usable class labels are pseudo-labelled by
a CNN classifier when --classifier is given (efficientnet_b0, 4-channel
RGB+mask, num_classes=2, the author's lab format; requires exactly two
--classes); otherwise they are skipped.
The classifier is an OPTIONAL extra: base install needs only numpy/cv2/PIL.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys

import cv2
import numpy as np
from PIL import Image

DEFAULT_CLASSES = ["PCT", "DCT"]   # class index = position + 1 (0 = background)
CLS_PATCH = 224                    # classifier input size
CLS_PAD = 32


def load_classifier(path: str, device: str = "cpu"):
    """Load the optional CNN pseudo-labeler (efficientnet_b0, 4-ch RGB+mask).

    Requires the ``classifier`` extra: pip install ".[classifier]"
    (torch + timm).  The checkpoint must be a state dict for
    timm.create_model('efficientnet_b0', in_chans=4, num_classes=2).
    """
    import torch
    import timm
    m = timm.create_model("efficientnet_b0", pretrained=False, in_chans=4,
                          num_classes=2, drop_rate=0.4)
    m.load_state_dict(torch.load(path, map_location=device))
    return m.eval().to(device)


def classify(model, img, polys, batch=64):
    """PCT/DCT class (0/1) for each polygon, from RGB+mask patches."""
    import torch
    dev = next(model.parameters()).device
    out, buf, idx = [None] * len(polys), [], []

    def flush():
        if not buf:
            return
        t = torch.from_numpy(np.stack(buf).transpose(0, 3, 1, 2) / 255).float().to(dev)
        with torch.no_grad():
            p = model(t).argmax(1).cpu().numpy()
        for j, k in enumerate(idx):
            out[k] = int(p[j])
        buf.clear(); idx.clear()

    H, W = img.shape[:2]
    for i, xy in enumerate(polys):
        x0 = max(0, int(xy[:, 0].min()) - CLS_PAD)
        y0 = max(0, int(xy[:, 1].min()) - CLS_PAD)
        x1 = min(W, int(xy[:, 0].max()) + CLS_PAD)
        y1 = min(H, int(xy[:, 1].max()) + CLS_PAD)
        if x1 - x0 < 4 or y1 - y0 < 4:
            out[i] = 0
            continue
        rgb = img[y0:y1, x0:x1]
        m = np.zeros((y1 - y0, x1 - x0), np.uint8)
        sh = xy.copy(); sh[:, 0] -= x0; sh[:, 1] -= y0
        cv2.fillPoly(m, [sh], 255)
        patch = np.concatenate([rgb, m[:, :, None]], axis=2)
        buf.append(cv2.resize(patch, (CLS_PATCH, CLS_PATCH),
                              interpolation=cv2.INTER_LINEAR))
        idx.append(i)
        if len(buf) >= batch:
            flush()
    flush()
    return [0 if v is None else v for v in out]


WSI_EXTS = (".svs", ".ndpi", ".qptiff", ".mrxs", ".tiff", ".scn", ".vms", ".bif")
FALLBACK_UM_PX = 0.27


def _open_wsi(path):
    try:
        import openslide
    except ImportError:
        sys.exit("openslide required for whole-slide files: "
                 'pip install ".[svs]" openslide-bin')
    return openslide.OpenSlide(path)


def slide_mpp(path: str):
    """Pixel size (um/px) recorded in a whole-slide file, or None."""
    if not path.lower().endswith(WSI_EXTS):
        return None
    s = _open_wsi(path)
    try:
        v = s.properties.get("openslide.mpp-x")
        return float(v) if v else None
    except ValueError:
        return None
    finally:
        s.close()


def load_slide(path: str, downsample: float = 1.0):
    """Read a slide as an RGB uint8 array; return (array, level_downsample).

    Plain images (.png/.jpg/.tif via PIL) are read at full resolution
    (level_downsample = 1).  Whole-slide files (.svs/.ndpi/... via openslide,
    the ``svs`` extra) are read from the pyramid level closest to, but not
    coarser than, ``downsample`` -- so a 40x slide destined for 1 um/px never
    has to fit in memory at full resolution.  Annotation coordinates (level-0
    pixels) must be divided by the returned level_downsample.
    """
    if path.lower().endswith(WSI_EXTS):
        s = _open_wsi(path)
        try:
            level = s.get_best_level_for_downsample(max(1.0, downsample))
            ds = float(s.level_downsamples[level])
            arr = np.array(s.read_region((0, 0), level, s.level_dimensions[level])
                           .convert("RGB"))
        finally:
            s.close()
        return arr, ds
    return np.asarray(Image.open(path).convert("RGB")), 1.0


def _norm(name) -> str:
    return str(name or "").strip().casefold()


def _geojson_features(data):
    """Yield GeoJSON Feature dicts from a FeatureCollection / list / Feature."""
    if isinstance(data, list):
        for d in data:
            yield from _geojson_features(d)
    elif isinstance(data, dict):
        if data.get("type") == "FeatureCollection":
            yield from _geojson_features(data.get("features", []))
        elif data.get("type") == "Feature":
            yield data


def parse_annotations(json_path):
    """Return (polys, labels) from a QuPath GeoJSON or legacy JSON file.

    polys: list of (N,2) float point arrays in level-0 pixel coordinates; labels: list of str as written in
    the file ("" when a polygon has no class).  Non-polygon objects (points,
    lines) are ignored.
    """
    with open(json_path, encoding="utf-8") as f:
        data = json.load(f)
    polys, labels = [], []

    if isinstance(data, dict) and "annotation" in data:          # legacy format
        for e in data["annotation"].get("elements", []):
            pts = e.get("points", [])
            if len(pts) < 4 or e.get("type", "polyline") != "polyline":
                continue
            polys.append(np.array([[p[0], p[1]] for p in pts], np.float64))
            labels.append(str((e.get("label") or {}).get("value", "")))
        return polys, labels

    feats = list(_geojson_features(data))
    if not feats:
        raise ValueError(
            f"{json_path}: not a recognised annotation file (expected QuPath "
            "GeoJSON or {\"annotation\": {\"elements\": [...]}})")
    for ft in feats:
        geom = ft.get("geometry") or {}
        gtype = geom.get("type")
        if gtype == "Polygon":
            rings = [geom["coordinates"][0]] if geom.get("coordinates") else []
        elif gtype == "MultiPolygon":
            rings = [poly[0] for poly in geom.get("coordinates", []) if poly]
        else:
            continue                                   # points, lines, ...
        props = ft.get("properties") or {}
        cls = props.get("classification") or {}
        name = cls.get("name", "") if isinstance(cls, dict) else str(cls)
        for ring in rings:
            if len(ring) < 3:
                continue
            polys.append(np.array([[p[0], p[1]] for p in ring], np.float64))
            labels.append(str(name))
    return polys, labels


ANN_EXTS = (".geojson", ".json")


def pair_slides(json_dir, image_dir):
    """Return [(out_name, annotation_path, image_path_or_None)], sorted."""
    ann = sorted(p for p in glob.glob(os.path.join(json_dir, "*"))
                 if p.lower().endswith(ANN_EXTS) and os.path.isfile(p))
    images = [p for p in glob.glob(os.path.join(image_dir, "*"))
              if os.path.isfile(p) and not p.lower().endswith(ANN_EXTS)]
    by_stem = {}
    for p in images:
        by_stem.setdefault(os.path.splitext(os.path.basename(p))[0], p)

    out = []
    for jp in ann:
        stem = os.path.splitext(os.path.basename(jp))[0]
        # QuPath export scripts often keep the image extension: case12.svs.geojson
        bare = os.path.splitext(stem)[0]
        if stem in by_stem or bare in by_stem:               # same-stem pairing
            key = stem if stem in by_stem else bare
            out.append((key, jp, by_stem[key]))
            continue
        m = re.search(r"(\d+)$", stem)                       # *_<N>.json -> <N>_*
        if m:
            n = int(m.group(1))
            hits = sorted(p for p in images
                          if re.match(rf"^0*{n}_", os.path.basename(p)))
            out.append((f"slide{n:03d}", jp, hits[0] if hits else None))
        else:
            out.append((stem, jp, None))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--json-dir", required=True,
                    help="dir of QuPath annotation exports (*.geojson / *.json)")
    ap.add_argument("--image-dir", required=True,
                    help="dir of slide images (.png/.jpg/.tif, or .svs/.ndpi/... with the [svs] extra)")
    ap.add_argument("--out", default="output", help="output corpus dir (default: output)")
    ap.add_argument("--classes", nargs="+", default=DEFAULT_CLASSES,
                    help="class names as written in QuPath (case-insensitive); "
                         "label value = position+1, 0 = background (default: PCT DCT)")
    ap.add_argument("--source-um-px", type=float, default=None,
                    help="pixel size of the source images in um/px (default: read from "
                         f"whole-slide metadata, else {FALLBACK_UM_PX})")
    ap.add_argument("--target-um-px", type=float, default=1.0,
                    help="working resolution of the corpus in um/px (default: 1.0; "
                         "set equal to --source-um-px to keep native resolution)")
    ap.add_argument("--skip-unknown", action="store_true",
                    help="drop polygons whose class is not in --classes instead of "
                         "skipping the whole slide")
    ap.add_argument("--classifier", default=None,
                    help="optional CNN checkpoint for pseudo-labelling unlabelled slides "
                         "(needs the [classifier] extra and exactly two --classes)")
    ap.add_argument("--force", action="store_true", help="overwrite existing slide pairs")
    args = ap.parse_args(argv)

    if args.classifier and len(args.classes) != 2:
        ap.error("--classifier supports exactly two --classes")

    os.makedirs(os.path.join(args.out, "images"), exist_ok=True)
    os.makedirs(os.path.join(args.out, "labels"), exist_ok=True)

    clf = load_classifier(args.classifier) if args.classifier else None

    slides = pair_slides(args.json_dir, args.image_dir)
    if not slides:
        sys.exit(f"no *.geojson / *.json annotation files found under {args.json_dir}")

    class_index = {_norm(name): i + 1 for i, name in enumerate(args.classes)}
    K = len(args.classes)

    counts = [0] * (K + 1)
    n_slide = n_existing = 0
    warned_um = False
    for name, jp, img_path in slides:
        ip = os.path.join(args.out, "images", f"{name}.png")
        lp = os.path.join(args.out, "labels", f"{name}.png")
        if os.path.exists(ip) and os.path.exists(lp) and not args.force:
            print(f"{name}: already built, skipped (use --force to rebuild)")
            n_existing += 1
            continue
        if img_path is None:
            print(f"{name}: no matching image in {args.image_dir}, skipped "
                  f"(name it '{name}.<ext>' or '<N>_*' for '*_<N>.json')")
            continue

        try:
            polys, raw = parse_annotations(jp)
        except (ValueError, KeyError, json.JSONDecodeError) as e:
            print(f"{name}: could not read annotations ({e}), skipped")
            continue
        manual = [_norm(m) for m in raw]
        img = None
        src_um = args.source_um_px or slide_mpp(img_path)
        if src_um is None:
            src_um = FALLBACK_UM_PX
            if not warned_um:
                print(f"note: --source-um-px not given and no pixel size in the image "
                      f"metadata; assuming {FALLBACK_UM_PX} um/px", file=sys.stderr)
                warned_um = True
        scale = src_um / args.target_um_px          # level-0 px -> output px
        unknown = sorted({r for r, m in zip(raw, manual) if m not in class_index})

        if polys and not unknown:
            cls = [class_index[m] for m in manual]
            src = "manual"
        elif polys and args.skip_unknown and any(m in class_index for m in manual):
            keep = [i for i, m in enumerate(manual) if m in class_index]
            dropped = len(polys) - len(keep)
            polys = [polys[i] for i in keep]
            cls = [class_index[manual[i]] for i in keep]
            src = f"manual, {dropped} unknown dropped"
        elif polys and clf is not None:
            img, ds = load_slide(img_path)           # classifier works at level 0
            cls = classify(clf, img, [np.round(p).astype(np.int32) for p in polys])
            # cls is 0/1 from the CNN
            cls = [c + 1 for c in cls]
            src = "classifier"
        else:
            if not polys:
                print(f"{name}: no polygon annotations in {os.path.basename(jp)}, skipped")
            else:
                shown = ", ".join(repr(u) if u else "<unclassified>" for u in unknown)
                print(f"{name}: labels {shown} not in --classes "
                      f"{' '.join(args.classes)}; skipped "
                      f"(add them to --classes, or pass --skip-unknown)")
            continue

        if img is None:
            img, ds = load_slide(img_path, downsample=1.0 / scale)
        H, W = img.shape[:2]
        lab = np.zeros((H, W), np.uint8)
        for xy, c in zip(polys, cls):
            cv2.fillPoly(lab, [np.round(xy / ds).astype(np.int32)], int(c))

        # output size is defined from level-0 dimensions, whatever level was read
        size = (max(1, round(W * ds * scale)), max(1, round(H * ds * scale)))
        small = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
        labs = cv2.resize(lab, size, interpolation=cv2.INTER_NEAREST)
        Image.fromarray(small).save(ip)
        Image.fromarray(labs).save(lp)

        per = [sum(1 for c in cls if c == k) for k in range(1, K + 1)]
        for k, v in enumerate(per, 1):
            counts[k] += v
        n_slide += 1
        summary = "  ".join(f"{args.classes[k]} {v:4d}" for k, v in enumerate(per))
        print(f"{name}: {len(polys):4d} profiles  {summary}  [{src}]  "
              f"{round(W * ds)}x{round(H * ds)} @ {src_um:g} um/px -> "
              f"{size[0]}x{size[1]} @ {args.target_um_px:g} um/px", flush=True)

    tot = sum(counts)
    print(f"\n{n_slide} slides -> {args.out}")
    if tot:
        print(f"{tot} labelled profiles: " + "  ".join(
            f"{args.classes[k - 1]} {counts[k]} ({100 * counts[k] / tot:.1f}%)"
            for k in range(1, K + 1)))
    if n_slide == 0 and n_existing == 0:
        print("nothing was built -- see the per-slide messages above", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
