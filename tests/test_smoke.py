"""Smoke tests: run the CLI end-to-end on tiny synthetic inputs."""
import json
import os

import numpy as np
import pytest
from PIL import Image

from qupath_corpus.build_corpus import main, parse_annotations

HERE = os.path.dirname(__file__)
EXAMPLES = os.path.join(HERE, "..", "examples")

SQUARE = [[10, 10], [40, 10], [40, 40], [10, 40], [10, 10]]
TRI = [[60, 60], [90, 60], [75, 90], [60, 60]]


def _write_image(path, w=100, h=100):
    Image.fromarray(np.full((h, w, 3), 200, np.uint8)).save(path)


def _feature(ring, name):
    props = {"objectType": "annotation"}
    if name is not None:
        props["classification"] = {"name": name, "color": [255, 0, 0]}
    return {"type": "Feature", "properties": props,
            "geometry": {"type": "Polygon", "coordinates": [ring]}}


def _build(tmp_path, *extra):
    out = tmp_path / "out"
    code = main(["--json-dir", str(tmp_path / "ann"), "--image-dir", str(tmp_path / "img"),
                 "--out", str(out), "--source-um-px", "1", "--target-um-px", "1", *extra])
    return code, out


def _setup(tmp_path, data, ann_name="s1.geojson", img_name="s1.png"):
    (tmp_path / "ann").mkdir()
    (tmp_path / "img").mkdir()
    (tmp_path / "ann" / ann_name).write_text(json.dumps(data), encoding="utf-8")
    _write_image(tmp_path / "img" / img_name)


def test_shipped_example_builds(tmp_path):
    out = tmp_path / "corpus"
    code = main(["--json-dir", os.path.join(EXAMPLES, "annotations"),
                 "--image-dir", os.path.join(EXAMPLES, "images"),
                 "--out", str(out), "--classes", "PCT", "DCT"])
    assert code == 0
    img = np.asarray(Image.open(out / "images" / "example_slide.png"))
    lab = np.asarray(Image.open(out / "labels" / "example_slide.png"))
    assert img.shape[:2] == lab.shape
    assert set(np.unique(lab)) == {0, 1, 2}


def test_geojson_case_insensitive_and_k_classes(tmp_path):
    fc = {"type": "FeatureCollection",
          "features": [_feature(SQUARE, "Tumor"), _feature(TRI, "stroma")]}
    _setup(tmp_path, fc)
    code, out = _build(tmp_path, "--classes", "tumor", "Stroma", "Necrosis")
    assert code == 0
    lab = np.asarray(Image.open(out / "labels" / "s1.png"))
    assert lab[25, 25] == 1 and lab[70, 75] == 2 and lab[95, 5] == 0


def test_single_class_and_bare_feature_list(tmp_path):
    _setup(tmp_path, [_feature(SQUARE, "Tumor")])
    code, out = _build(tmp_path, "--classes", "Tumor")
    assert code == 0
    assert np.asarray(Image.open(out / "labels" / "s1.png"))[25, 25] == 1


def test_unknown_label_skips_slide_unless_skip_unknown(tmp_path):
    _setup(tmp_path, [_feature(SQUARE, "Tumor"), _feature(TRI, None)])
    code, _ = _build(tmp_path, "--classes", "Tumor")
    assert code == 1                                   # nothing built
    code, out = _build(tmp_path, "--classes", "Tumor", "--skip-unknown")
    assert code == 0
    lab = np.asarray(Image.open(out / "labels" / "s1.png"))
    assert lab[25, 25] == 1 and lab[70, 75] == 0


def test_legacy_format_numbered_pairing(tmp_path):
    legacy = {"annotation": {"elements": [
        {"type": "polyline", "closed": True, "label": {"value": "PCT"},
         "points": [[x, y, 0] for x, y in SQUARE]}]}}
    _setup(tmp_path, legacy, ann_name="tubules_7.json", img_name="7_scan.png")
    code, out = _build(tmp_path)
    assert code == 0
    assert (out / "labels" / "slide007.png").exists()


def test_multipolygon_parsed(tmp_path):
    p = tmp_path / "m.geojson"
    p.write_text(json.dumps({"type": "Feature", "properties": {"classification": {"name": "A"}},
                             "geometry": {"type": "MultiPolygon",
                                          "coordinates": [[SQUARE], [TRI]]}}))
    polys, labels = parse_annotations(str(p))
    assert len(polys) == 2 and labels == ["A", "A"]


def test_pairs_annotation_named_with_image_extension(tmp_path):
    _setup(tmp_path, [_feature(SQUARE, "A")], ann_name="case12.svs.geojson",
           img_name="case12.png")
    code, out = _build(tmp_path, "--classes", "A")
    assert code == 0
    assert (out / "labels" / "case12.png").exists()


def test_wsi_pyramid_level_read_stays_aligned(tmp_path):
    """A pyramidal TIFF read at a coarse level must give the same labels."""
    tifffile = pytest.importorskip("tifffile")
    pytest.importorskip("openslide")
    from qupath_corpus.build_corpus import load_slide

    (tmp_path / "ann").mkdir()
    (tmp_path / "img").mkdir()
    full = np.full((1024, 1024, 3), 230, np.uint8)
    full[256:512, 256:512] = (200, 0, 0)               # class-1 square, level-0 px
    path = tmp_path / "img" / "wsi.tiff"
    with tifffile.TiffWriter(path) as tw:              # generic tiled pyramid
        for f in (1, 4):
            lvl = full[::f, ::f]
            tw.write(lvl, tile=(256, 256), photometric="rgb", subfiletype=int(f > 1),
                     resolution=(1e4 / 0.25 / f, 1e4 / 0.25 / f), resolutionunit="CENTIMETER")
    sq = [[256, 256], [512, 256], [512, 512], [256, 512], [256, 256]]
    (tmp_path / "ann" / "wsi.geojson").write_text(json.dumps([_feature(sq, "A")]))

    _, ds = load_slide(str(path), downsample=4.0)
    assert ds == pytest.approx(4.0)                    # coarse level actually used

    out = tmp_path / "out"
    code = main(["--json-dir", str(tmp_path / "ann"), "--image-dir", str(tmp_path / "img"),
                 "--out", str(out), "--classes", "A",
                 "--source-um-px", "0.25", "--target-um-px", "1.0"])
    assert code == 0
    img = np.asarray(Image.open(out / "images" / "wsi.png"))
    lab = np.asarray(Image.open(out / "labels" / "wsi.png"))
    assert lab.shape == (256, 256) and img.shape[:2] == (256, 256)
    red = img[..., 0].astype(int) - img[..., 1].astype(int) > 100
    assert ((lab == 1) == red).mean() > 0.99           # labels sit on the red square
