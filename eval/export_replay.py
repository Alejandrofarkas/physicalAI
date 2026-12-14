"""Export the recorded decisions as a self-contained bundle for the offline web panel.

    python -m eval.export_replay

Writes web/replay/replay.json and ~60 reduced photos in web/replay/img/. The photos come from
the VisA dataset (CC BY 4.0, Amazon) and are redistributed with attribution (see web/replay/
ATRIBUCION.md). No API calls are made.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from PIL import Image

from eval.sweep import DEFAULT_DBS

RAW = Path("data/raw")
OUT = Path("web/replay")
OBJECTS = ("candle", "capsules", "cashew", "chewinggum")
MAX_EDGE = 560
LATENCY_NOTE = "per-piece latency/cost come from run 1"


def _load_details(db: Path) -> dict[str, dict]:
    """Per image: p, labels, costs and latencies of both models in one recorded run."""
    import sqlite3

    conn = sqlite3.connect(db)
    out: dict[str, dict] = {}
    q = ("SELECT run_id, image, object, label_true, label_pred, p_defective, cost_usd, latency_s"
         " FROM decisions WHERE split='evaluation'")
    for run_id, image, obj, truth, pred, p, cost, lat in conn.execute(q):
        d = out.setdefault(image, {"object": obj, "truth": "defective" if truth == "anomaly"
                                   else "normal"})
        side = "cheap" if run_id.startswith("cheap") else "strong"
        d[side] = {"label": pred, "p": p, "cost": cost, "lat": lat}
    conn.close()
    return out


def pick_pieces(images: list[str], details: dict, per_object: int, seed: int) -> list[str]:
    """Stratified, seeded sample: per object, ~half defective, ~half normal."""
    rng = random.Random(seed)
    chosen: list[str] = []
    for obj in OBJECTS:
        for truth, n in (("defective", per_object - per_object // 2), ("normal", per_object // 2)):
            pool = sorted(i for i in images if details[i]["object"] == obj
                          and details[i]["truth"] == truth)
            chosen += rng.sample(pool, n)
    rng.shuffle(chosen)
    return chosen


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-object", type=int, default=15)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()

    runs = [_load_details(Path(d)) for d in DEFAULT_DBS]
    images = sorted(set.intersection(*[set(r) for r in runs]))
    # sanity: same ground truth in every run
    assert all(runs[0][i]["truth"] == runs[1][i]["truth"] for i in images)

    def enc(d: dict) -> list:
        """[p, cheap_defective, cheap_cost, strong_defective(-1 = none), strong_cost]"""
        s = d["strong"]["label"]
        return [d["cheap"]["p"], int(d["cheap"]["label"] == "defective"), d["cheap"]["cost"],
                -1 if s is None else int(s == "defective"), d["strong"]["cost"]]

    allp = [{"t": int(runs[0][i]["truth"] == "defective"), "r": [enc(r[i]) for r in runs]}
            for i in images]

    featured = pick_pieces(images, runs[0], args.per_object, args.seed)
    (args.out / "img").mkdir(parents=True, exist_ok=True)
    pieces = []
    for n, image in enumerate(featured):
        name = f"p{n:02d}.jpg"
        im = Image.open(RAW / image).convert("RGB")
        im.thumbnail((MAX_EDGE, MAX_EDGE))
        im.save(args.out / "img" / name, "JPEG", quality=78, optimize=True)
        d = runs[0][image]
        pieces.append({
            "id": n + 1, "object": d["object"], "truth": d["truth"], "image": f"img/{name}",
            "source": image,
            "cheap": {"p": d["cheap"]["p"], "label": d["cheap"]["label"],
                      "cost": d["cheap"]["cost"], "lat": d["cheap"]["lat"]},
            "strong": {"p": d["strong"]["p"], "label": d["strong"]["label"],
                       "cost": d["strong"]["cost"], "lat": d["strong"]["lat"]},
        })

    bundle = {
        "meta": {"lo": 0.2, "hi": 0.5, "runs": len(runs), "n_eval": len(allp),
                 "models": {"cheap": "Haiku 5.5", "strong": "Sonnet 5.5"},
                 "dataset": "VisA (Amazon), CC BY 4.0", "note": LATENCY_NOTE},
        "pieces": pieces,
        "all": allp,
    }
    (args.out / "replay.json").write_text(json.dumps(bundle, separators=(",", ":")),
                                          encoding="utf-8")
    size_img = sum(f.stat().st_size for f in (args.out / "img").glob("*.jpg")) / 1e6
    print(f"{len(pieces)} pieces, {len(allp)} evaluation rows, images {size_img:.1f} MB")


if __name__ == "__main__":
    main()
