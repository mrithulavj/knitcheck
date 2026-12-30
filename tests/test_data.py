import zipfile

import cv2
import numpy as np
import pandas as pd
import pytest

from knitcheck.data import importers, manifest, splits
from knitcheck.data import synthetic as syn
from knitcheck.data.augment import motion_blur
from knitcheck.data.build_synthetic import build
from knitcheck.schema import CLASSES


def test_synthetic_boxes_cover_the_drawn_change():
    for k, kind in enumerate(CLASSES):
        rng = np.random.default_rng(k)
        f = syn.Fabric("white", "jersey", "solid", 6)
        img = syn.render_fabric(rng, f, 300, 300)
        before = img.copy()
        box = syn.add_defect(rng, img, kind, f)
        ys, xs = np.where(np.abs(img - before).max(2) > 14)
        assert box == (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1)


def test_synthetic_domains_do_not_leak(cfg):
    df = build(cfg)
    train = df[df.role == "train"]
    for role, col in (("test_unseen_colour", "colour"), ("test_unseen_texture", "structure"), ("test_unseen_pattern", "pattern")):
        assert not set(train[col]) & set(df[df.role == role][col])
    label = manifest.read_labels(df[df.n_defects > 0].image.iloc[0], 416, 416)
    assert label and all(-0.01 <= b[1] < b[3] <= 416.01 for b in label)


def test_polygons_and_boxes_become_boxes():
    assert importers.parse_label("1 0.5 0.5 0.2 0.4") == [(1, 0.4, 0.3, 0.6, 0.7)]
    assert importers.parse_label("2 0.1 0.2 0.5 0.2 0.3 0.9\n") == [(2, 0.1, 0.2, 0.5, 0.9)]
    with pytest.raises(ValueError):
        importers.parse_label("0 0.1 0.2 0.3")


def test_class_names_map():
    assert [importers.canonical_class(n) for n in ("Needle Mark", "Hole Defect", "stains", "Missing-Yarn", "Defect-free")] == \
        ["needle_mark", "hole", "stain", "missing_yarn", None]
    with pytest.raises(ValueError):
        importers.canonical_class("knot")


def _photo(seed, colour="navy"):
    rng = np.random.default_rng(seed)
    return syn.make_sample(rng, syn.Fabric(colour, "jersey", "solid", 6), 160, True)[0]


@pytest.fixture
def fabrid_zip(tmp_path):
    """Imitates the published Roboflow export: polygon labels, class order differing from ours, bursts across splits."""
    root = tmp_path / "export"
    colours = ["navy", "red", "green", "white", "teal", "mustard"]
    for i in range(48):
        split = ("train", "valid", "test")[i % 3]
        for d in ("images", "labels"):
            (root / split / d).mkdir(parents=True, exist_ok=True)
        name = f"IMG_20260905_{5 + i // 3:02d}00{(i % 3) * 5:02d}_jpg.rf.{i:032x}"  # bursts of 3, five seconds apart
        cv2.imwrite(str(root / split / "images" / f"{name}.jpg"), _photo(i, colours[i // 3 % 6]))
        (root / split / "labels" / f"{name}.txt").write_text("" if (i // 3) % 2 else "1 0.2 0.2 0.4 0.2 0.4 0.5 0.2 0.5")
    (root / "data.yaml").write_text("names: ['Hole', 'Missing Yarn', 'Needle Mark', 'Stains']\nnc: 4\n")
    path = tmp_path / "fabrid.zip"
    with zipfile.ZipFile(path, "w") as z:
        for p in root.rglob("*"):
            z.write(p, p.relative_to(root))
    return path


def test_fabrid_import(fabrid_zip, cfg):
    df = importers.import_yolo_export(fabrid_zip, cfg)
    assert len(df) == 48
    assert df.groupby("group").role.nunique().max() == 1            # nothing straddles a split
    assert df.groupby("group").size().min() >= 3                    # each burst became one group
    assert {"train", "val", "test_seen"} <= set(df.role)
    bad = df[df.n_defects > 0].image.iloc[0]
    assert manifest.read_labels(bad, 1, 1)[0][0] == CLASSES.index("missing_yarn")  # ids remapped by name
    unseen = df[df.role == "test_unseen_colour"]
    assert len(unseen) and not set(unseen.colour) & set(df[df.role == "train"].colour)


def test_import_refuses_to_delete_foreign_folder(fabrid_zip, cfg, tmp_path):
    keep = tmp_path / "data" / "fabrid" / "mine.txt"
    keep.parent.mkdir(parents=True)
    keep.write_text("x")
    with pytest.raises(FileExistsError):
        importers.import_yolo_export(fabrid_zip, cfg)
    assert keep.exists()


def _local(tmp_path, rows):
    src = tmp_path / "mill"
    for d in ("images", "labels"):
        (src / d).mkdir(parents=True)
    for i, r in enumerate(rows):
        cv2.imwrite(str(src / "images" / r["file"]), _photo(i))
    pd.DataFrame(rows).to_csv(src / "metadata.csv", index=False)
    return src


def test_local_samples_need_a_label_or_clean_mark(cfg, tmp_path):
    base = {"colour": "navy", "structure": "jersey", "pattern": "solid"}
    src = _local(tmp_path, [{"file": f"{i}.jpg", "order_id": f"o{i // 4}", "role": "clean", **base} for i in range(12)]
                 + [{"file": "bad.jpg", "order_id": "o3", "role": "", **base}])
    with pytest.raises(ValueError, match="no label file"):
        importers.import_local(src, cfg)
    (src / "labels" / "bad.txt").write_text("0 0.5 0.5 0.1 0.1")
    df = importers.import_local(src, cfg)
    assert len(df) == 13 and df.groupby("group").role.nunique().max() == 1


def test_near_duplicates_share_a_group():
    img = _photo(1)
    h = [splits.dhash(img), splits.dhash(cv2.convertScaleAbs(img, alpha=1.02)), splits.dhash(_photo(9))]
    g = splits.group_images(["a", "b", "c"], h)
    assert g[0] == g[1]


def test_motion_blur_is_vertical():
    img = np.zeros((41, 41, 3), np.uint8)
    img[20, 20] = 255
    out = motion_blur(img, 8)[..., 0]
    assert (out[:, 20] > 0).sum() in (8, 9) and (out[20] > 0).sum() == 1
