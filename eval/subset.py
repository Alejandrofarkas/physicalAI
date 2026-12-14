"""Deterministic calibration/evaluation subset of VisA (balanced normal/anomaly).

Writes a manifest of image paths and labels only; images are never copied or committed.
Run: python -m eval.subset
"""

from __future__ import annotations

import csv
import random
from pathlib import Path

OBJECTS = ("candle", "capsules", "cashew", "chewinggum")
SEED = 7
CALIB_PER_CLASS = 12  # per object and label -> 96 calibration images
EVAL_PER_CLASS = 75  # per object and label -> 600 evaluation images
RAW = Path("data/raw")
MANIFEST = Path("eval/manifests/subset.csv")


def load_rows(raw: Path, obj: str) -> tuple[list[str], list[str]]:
    """Return (normal_paths, anomaly_paths) for one object from its annotation CSV."""
    normal: list[str] = []
    anomaly: list[str] = []
    with open(raw / obj / "image_anno.csv", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            (normal if row["label"] == "normal" else anomaly).append(row["image"])
    return sorted(normal), sorted(anomaly)


def build_manifest(raw: Path = RAW, objects=OBJECTS, seed: int = SEED) -> list[dict]:
    rng = random.Random(seed)
    out: list[dict] = []
    for obj in objects:
        normal, anomaly = load_rows(raw, obj)
        for label, paths in (("normal", normal), ("anomaly", anomaly)):
            need = CALIB_PER_CLASS + EVAL_PER_CLASS
            if len(paths) < need:
                raise ValueError(f"{obj}/{label}: {len(paths)} images, need {need}")
            picked = rng.sample(paths, need)
            for i, image in enumerate(picked):
                split = "calibration" if i < CALIB_PER_CLASS else "evaluation"
                out.append({"object": obj, "split": split, "label": label, "image": image})
    return out


def write_manifest(rows: list[dict], path: Path = MANIFEST) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["object", "split", "label", "image"])
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    rows = build_manifest()
    write_manifest(rows)
    print(f"wrote {len(rows)} rows to {MANIFEST}")
