"""Generate a fully synthetic demo corpus for qupath-corpus-builder.

Creates fake "slide" images (textured background + roughly tubule-shaped
blobs) and matching QuPath GeoJSON annotations -- the same format QuPath writes
from File > Export objects as GeoJSON -- with manually labelled PCT/DCT
polygons, then runs the builder end-to-end.  No real histology anywhere: this
exercises the exact pipeline shape users will run on their own data.

    qupath-corpus-demo [--n-slides 3] [--out demo-data/output]

Outputs (under --out):
    raw_images/slide_01.png ...      synthetic "slides"
    annotations/slide_01.geojson ... matching QuPath GeoJSON exports
    corpus/images/slide_01.png ...   built RGB training images
    corpus/labels/slide_01.png ...   built label maps (0 bg, 1 PCT, 2 DCT)
"""

import argparse
import json
import os

import cv2
import numpy as np

def _rng(r):
    return np.random.RandomState(r)


def make_fake_slide(r, height=200, width=260, n_tubules=8):
    """Textured 'H&E-ish' background plus distinct PCT/DCT blob clusters."""
    img = (r.randint(190, 235, (height, width, 3))
             .astype(np.uint8))
    # low-frequency texture so it doesn't look flat
    blur = cv2.GaussianBlur(
        r.randint(0, 40, (height, width, 3)).astype(np.uint8), (15, 15), 0)
    img = cv2.addWeighted(img, 0.9, blur, 0.1, 0)

    # nuclei-ish speckle
    speck = r.rand(height, width)
    img[speck > 0.985] = (60, 60, 140)

    polys = []
    for i in range(n_tubules):
        cy, cx = r.randint(30, height - 30), r.randint(30, width - 30)
        a, b = r.randint(6, 12), r.randint(5, 9)
        ang = r.uniform(0, np.pi)
        n = 14
        th = np.linspace(0, 2 * np.pi, n, endpoint=False)
        # jittered ellipse
        pts = np.stack([cx + a * np.cos(th) * (1 + 0.25 * r.randn(n)),
                        cy + b * np.sin(th + ang) * (1 + 0.25 * r.randn(n))],
                       axis=1).astype(np.float32)
        poly = pts.reshape(-1, 1, 2).astype(np.int32)
        color = (150, 90, 190) if i % 2 == 0 else (120, 140, 170)
        cv2.fillPoly(img, [poly], color)
        polys.append((pts, "PCT" if i % 2 == 0 else "DCT"))

    img = cv2.GaussianBlur(img, (3, 3), 0)
    return img, polys


def write_qupath_geojson(path, polys):
    """Write polygons the way QuPath's 'Export objects as GeoJSON' does."""
    colors = {"PCT": [150, 90, 190], "DCT": [120, 140, 170]}
    features = []
    for pts, label in polys:
        ring = [[float(x), float(y)] for x, y in pts]
        ring.append(ring[0])                       # GeoJSON rings are closed
        features.append({
            "type": "Feature",
            "geometry": {"type": "Polygon", "coordinates": [ring]},
            "properties": {
                "objectType": "annotation",
                "classification": {"name": label, "color": colors[label]},
            },
        })
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"type": "FeatureCollection", "features": features}, f)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-slides", type=int, default=3,
                    help="number of synthetic slides (default: 3)")
    ap.add_argument("--out", default="demo-data/output",
                    help="output directory (default: demo-data/output)")
    ap.add_argument("--force", action="store_true",
                    help="regenerate slides and rebuild the corpus")
    args = ap.parse_args(argv)

    root = args.out
    img_dir = os.path.join(root, "raw_images")
    json_dir = os.path.join(root, "annotations")
    corpus = os.path.join(root, "corpus")
    for d in (img_dir, json_dir, corpus):
        os.makedirs(d, exist_ok=True)

    existing = [f for f in os.listdir(img_dir) if f.endswith(".png")]
    if existing and not args.force:
        print(f"found {len(existing)} demo slides in {img_dir}; "
              f"use --force to regenerate")
    else:
        for s in range(args.n_slides):
            r = _rng(1000 + s)
            img, polys = make_fake_slide(r)
            stem = f"slide_{s + 1:02d}"
            cv2.imwrite(os.path.join(img_dir, f"{stem}.png"), img)
            write_qupath_geojson(os.path.join(json_dir, f"{stem}.geojson"),
                                 polys)
        print(f"wrote {args.n_slides} synthetic slide+JSON pairs to {root}")

    print("running builder...")
    from qupath_corpus.build_corpus import main as build_main
    cmd = ["--json-dir", json_dir, "--image-dir", img_dir, "--out", corpus,
           "--classes", "PCT", "DCT", "--source-um-px", "0.27"]
    if args.force:
        cmd.append("--force")
    code = build_main(cmd)
    if code == 0:
        print(f"\ndone. Training pairs are in {os.path.join(corpus, 'images')} "
              f"and {os.path.join(corpus, 'labels')}.")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
