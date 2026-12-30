import numpy as np
import pytest

from knitcheck.config import MODELS
from knitcheck.data import synthetic as syn

pytestmark = pytest.mark.skipif(not (MODELS / "synthetic" / "anomaly" / "patchcore.pt").exists(), reason="no trained model")


def _images(seed, n, fabric, clean):
    return [syn.make_sample(np.random.default_rng([seed, i]), fabric, 320, clean)[0] for i in range(n)]


def test_patchcore_refit_learns_a_new_fabric():
    from knitcheck.inference.detectors import AnomalyDetector

    # solid on purpose: on stripes the refit model finds only about a third of defects (see README, Limits)
    f = syn.Fabric("mustard", "pique", "solid", 6.5)
    base = AnomalyDetector(MODELS / "synthetic" / "anomaly")
    new = base.calibrated(_images(1, 8, f, True))
    clean = _images(2, 6, f, True)
    assert sum(bool(new.detect(i)) for i in clean) < sum(bool(base.detect(i)) for i in clean)
    assert base.model.bank is not new.model.bank
    assert sum(bool(new.detect(i)) for i in _images(3, 6, f, False)) >= 3


@pytest.mark.skipif(not (MODELS / "synthetic" / "yolo" / "weights.pt").exists(), reason="no trained model")
def test_yolo_finds_a_clear_hole():
    from knitcheck.inference.detectors import YoloDetector

    rng, f = np.random.default_rng(5), syn.Fabric("white", "jersey", "solid", 6.5)
    img = syn.render_fabric(rng, f, 416, 416)
    x1, y1, x2, y2 = syn.add_defect(rng, img, "hole", f)
    found = YoloDetector(MODELS / "synthetic" / "yolo").detect(syn.finish(rng, img))
    assert any(d.category == "hole" and abs((d.box[0] + d.box[2]) / 2 - (x1 + x2) / 2) < 8 for d in found)
