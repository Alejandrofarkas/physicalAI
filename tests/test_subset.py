import csv
from collections import Counter

from eval.subset import build_manifest


def _fake_raw(tmp_path, objects):
    for obj in objects:
        d = tmp_path / obj
        d.mkdir()
        with open(d / "image_anno.csv", "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["image", "label", "mask"])
            for i in range(200):
                w.writerow([f"{obj}/Normal/{i}.JPG", "normal", ""])
            for i in range(100):
                w.writerow([f"{obj}/Anomaly/{i}.JPG", "some defect", f"{obj}/m/{i}.png"])


def test_manifest_is_balanced_and_disjoint(tmp_path):
    objects = ("a", "b")
    _fake_raw(tmp_path, objects)
    rows = build_manifest(tmp_path, objects)
    counts = Counter((r["split"], r["label"]) for r in rows)
    assert counts[("calibration", "normal")] == 24
    assert counts[("evaluation", "anomaly")] == 150
    assert len({r["image"] for r in rows}) == len(rows)  # no image twice


def test_manifest_is_deterministic(tmp_path):
    _fake_raw(tmp_path, ("a",))
    assert build_manifest(tmp_path, ("a",)) == build_manifest(tmp_path, ("a",))
