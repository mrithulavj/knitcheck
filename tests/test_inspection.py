import csv
import io

import numpy as np
import pytest

from knitcheck.data import synthetic as syn
from knitcheck.evaluation.experiments import make_roll_video, match_roll
from knitcheck.evaluation.metrics import score, wilson
from knitcheck.inference.detectors import DemoDetector, Detector
from knitcheck.inspection.grading import points, summarise
from knitcheck.inspection.motion import DIRECTIONS, FixedSpeed, MeasuredMotion, orient
from knitcheck.inspection.session import InspectionSession
from knitcheck.inspection.sources import FileSource
from knitcheck.inspection.store import Store, new_roll_id
from knitcheck.inspection.tracker import RollTracker
from knitcheck.reports import csv_report, pdf_report
from knitcheck.schema import Detection


@pytest.fixture(scope="module")
def strip():
    return syn.make_roll(np.random.default_rng(3), syn.Fabric("grey", "jersey", "solid", 6.5), 416, 2600, 4)[0]


@pytest.mark.parametrize("shift", [4, 17, 60, 140])
def test_measured_motion(strip, shift):
    m = MeasuredMotion()
    tops = range(2600 - 416, 2600 - 416 - 6 * shift, -shift)
    moved = [m.step(strip[t:t + 416], 0.1) for t in tops]
    assert moved[0] == 0
    assert np.allclose(moved[1:], shift, atol=2.5)


@pytest.mark.parametrize("structure,speed,stride", [("pique", 10, 1), ("jersey", 10, 1), ("terry", 20, 4), ("rib", 15, 2)])
def test_roll_length_on_repeating_knits(tmp_path, cfg, structure, speed, stride):
    """The stitch grid repeats and once made the estimator lose over a third of a roll."""
    path = tmp_path / "v.mp4"
    make_roll_video(path, 9, syn.Fabric("teal", structure, "solid", 6.5), speed, cfg, 4, length_px=2400, wobble=0.3)
    src, m, total, last = FileSource(str(path), stride), MeasuredMotion(), 0.0, None
    while (item := src.read()) is not None:
        total += m.step(item[0], 0 if last is None else item[1] - last)
        last = item[1]
    step = speed * 1000 / 60 / (300 / 416) / 25 * stride * 1.3
    assert 2400 - 416 - total < step + 0.015 * 2000 and total < (2400 - 416) * 1.015


def test_orientation_always_moves_down():
    vector = {"down": (0, 1), "up": (0, -1), "left": (-1, 0), "right": (1, 0)}
    for d in DIRECTIONS:
        a, b = np.zeros((21, 21, 3), np.uint8), np.zeros((21, 21, 3), np.uint8)
        dx, dy = vector[d]
        a[10, 10] = b[10 + 3 * dy, 10 + 3 * dx] = 255
        ra, rb = (np.argwhere(orient(x, d)[..., 0])[0] for x in (a, b))
        assert tuple(rb - ra) == (3, 0), d


def test_fixed_speed():
    assert FixedSpeed(60, 0.5).step(None, 0.1) == pytest.approx(200)


def test_one_defect_seen_often_is_counted_once_and_flicker_is_dropped():
    tr, frame = RollTracker(2), np.zeros((400, 400, 3), np.uint8)
    for i in range(10):
        y = 20 + 30 * i
        found = [Detection("hole" if i != 4 else "stain", 0.6, (100, y, 130, y + 30))]
        if i == 5:
            found.append(Detection("stain", 0.9, (300, 50, 320, 70)))
        tr.update(found, 0 if i == 0 else 30, frame)
    (t,) = tr.confirmed()
    assert t.category == "hole" and t.hits == 10
    assert t.box == (100, 350, 130, 380)


def test_two_defects_in_one_frame_stay_separate():
    tr, frame = RollTracker(2), np.zeros((400, 400, 3), np.uint8)
    for i in range(3):
        tr.update([Detection("hole", .7, (50, 100 + i, 70, 120 + i)), Detection("hole", .7, (90, 100 + i, 110, 120 + i))], 1, frame)
    assert len(tr.confirmed()) == 2


def _defect(cat, pos, size):
    return {"category": cat, "position_m": pos, "length_mm": size, "width_mm": 1}


def test_four_point_system():
    assert [points("stain", s * 25.4) for s in (3, 6, 9, 9.1)] == [1, 2, 3, 4]
    assert [points("hole", s * 25.4) for s in (1, 1.1)] == [2, 4]
    s = summarise([_defect("hole", 0.1, 40), _defect("hole", 0.2, 40), _defect("stain", 1.0, 10)], 9.144, 914.4)
    assert s["points"] == 5 and s["points_per_100_sqyd"] == 50 and s["grade"] == "Reject"  # 4 (capped) + 1 on 10 sq yd
    assert summarise([], 2, 900)["grade"] == "Not graded"
    assert summarise([], 10, 900)["grade"] == "Accept"


def test_score_definitions():
    rec = [{"truth": [(1, 10, 10, 20, 20)], "found": [("hole", .9, 10, 10, 20, 20), ("stain", .9, 50, 50, 60, 60)]},
           {"truth": [(0, 10, 10, 20, 20)], "found": []},
           {"truth": [], "found": [("hole", .9, 1, 1, 5, 5)]}, {"truth": [], "found": [("hole", .1, 1, 1, 5, 5)]}]
    s = score(rec, 0.5)
    assert s["recall"] == 0.5 and s["missed_defect_rate"] == 0.5 and s["false_positive_rate"] == 0.5
    assert s["precision"] == round(1 / 3, 4) and s["category_accuracy"] == 1
    lo, hi = wilson(5, 10)
    assert lo < 0.5 < hi and wilson(0, 0) is None


@pytest.fixture(scope="module")
def video(tmp_path_factory):
    from knitcheck.config import load_config

    path = tmp_path_factory.mktemp("v") / "roll.mp4"
    truth = make_roll_video(path, 1, syn.Fabric("white", "jersey", "solid", 6.5), 15, load_config(), n_defects=5,
                            length_px=1800, wobble=0.4)
    return path, truth


class Oracle(Detector):
    """Finds what differs from plain white fabric; isolates tracking and reporting from model quality."""
    kind, title, note, trained = "yolo", "Test detector", "Test", True

    def detect(self, frame):
        return [d for d in DemoDetector().detect(frame) if d.confidence > 0.6]


def test_demo_roll_end_to_end(video, cfg, tmp_path):
    path, truth = video
    store = Store(tmp_path / "var")
    s = InspectionSession(FileSource(str(path), 2), DemoDetector(), cfg, store, reference="=1+1", fabric="A & B <x>")
    s.run()
    assert s.error is None and s.status == "finished"
    roll, defects = store.roll(s.roll_id)
    assert roll["length_m"] == pytest.approx(1800 * 300 / 416 / 1000, rel=0.03)
    assert roll["summary"]["grade"] == "Demo only" and "DEMO MODE" in roll["provenance"]
    m = match_roll(truth, defects)
    assert m["found"] >= 3 and m["median_position_error_mm"] < 15
    rows = list(csv.DictReader(io.StringIO(csv_report.build(roll, defects).decode("utf-8-sig"))))
    assert len(rows) == len(defects) and rows[0]["reference"] == "'=1+1" and rows[0]["trained_model"] == "no"
    assert pdf_report.build(roll, defects)[:5] == b"%PDF-"


def test_empty_roll_reports(video, cfg, tmp_path):
    class Blind(Oracle):
        def detect(self, frame):
            return []

    store = Store(tmp_path / "var")
    s = InspectionSession(FileSource(str(video[0]), 6), Blind(), cfg, store)
    s.run()
    roll, defects = store.roll(s.roll_id)
    assert defects == [] and roll["summary"]["total_defects"] == 0
    assert len(csv_report.build(roll, defects).decode().splitlines()) == 2
    assert pdf_report.build(roll, defects)[:5] == b"%PDF-"


def test_partial_roll_is_saved_when_the_camera_fails(video, cfg, tmp_path):
    class Failing(FileSource):
        def read(self):
            if self.index > 10:
                raise RuntimeError("The camera stopped sending frames.")
            return super().read()

    store = Store(tmp_path / "var")
    s = InspectionSession(Failing(str(video[0])), Oracle(), cfg, store)
    s.run()
    assert s.status == "failed" and store.roll(s.roll_id)[0]["status"] == "incomplete"


def test_roll_ids_are_unique():
    assert len({new_roll_id() for _ in range(200)}) > 195
