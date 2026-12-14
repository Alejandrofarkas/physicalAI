"""Threshold sweep for the cost router: accuracy vs cost per decision, with uncertainty.

Reproduce with one command (fixed seed):
    python -m eval.sweep --out docs/pareto.png

Works only from recorded decisions (no API calls). Each recorded run is one sample of the
models' behaviour; we average over runs and bootstrap over images for a 95% interval.
"""

from __future__ import annotations

import argparse
import csv
import json
import sqlite3
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from agents.router import Route, RouterConfig, route

GRID_LO = (0.02, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50)
GRID_HI = (0.50, 0.60, 0.70, 0.80, 0.90, 1.00)
DEFAULT_DBS = (
    Path("eval/results/baseline_v2.sqlite"),
    Path("eval/results/baseline_v2_run2.sqlite"),
)
V1_DB = Path("eval/results/baseline.sqlite")


@dataclass
class Sample:
    """One image in one recorded run: ground truth plus what both models said."""

    truth: str  # "defective" | "normal"
    p: float | None  # cheap model p_defective
    cheap_label: str | None
    cheap_cost: float
    strong_label: str | None
    strong_cost: float


def load_run(db: Path, split: str) -> dict[str, Sample]:
    conn = sqlite3.connect(db)
    rows = conn.execute(
        "SELECT run_id, image, label_true, label_pred, p_defective, cost_usd FROM decisions"
        " WHERE split=?", (split,)).fetchall()
    conn.close()
    cheap: dict[str, tuple] = {}
    strong: dict[str, tuple] = {}
    for run_id, image, truth, pred, p, cost in rows:
        (cheap if run_id.startswith("cheap") else strong)[image] = (truth, pred, p, cost)
    out = {}
    for image, (truth, pred, p, cost) in cheap.items():
        s = strong[image]
        out[image] = Sample("defective" if truth == "anomaly" else "normal", p, pred, cost,
                            s[1], s[3])
    return out


def load_runs(dbs, split: str) -> tuple[list[str], list[dict[str, Sample]]]:
    runs = [load_run(Path(d), split) for d in dbs]
    images = sorted(set.intersection(*[set(r) for r in runs]))
    return images, runs


def decide(s: Sample, cfg: RouterConfig) -> tuple[bool, float, bool]:
    """Apply the router policy to one recorded sample -> (correct, cost, escalated)."""
    action, _ = route(s.p, cfg)
    cost = s.cheap_cost
    if action is Route.ACCEPT_NORMAL:
        final = "normal"
    elif action is Route.ACCEPT_DEFECTIVE:
        final = "defective"
    else:
        cost += s.strong_cost
        fallback = None if s.p is None else ("defective" if s.p >= 0.5 else "normal")
        final = s.strong_label if s.strong_label is not None else fallback
    return final == s.truth, cost, action is Route.ESCALATE


def evaluate(images, runs, cfg: RouterConfig) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-image mean (over runs) of correctness, cost and escalation."""
    acc = np.zeros(len(images))
    cost = np.zeros(len(images))
    esc = np.zeros(len(images))
    for run in runs:
        for i, img in enumerate(images):
            c, k, e = decide(run[img], cfg)
            acc[i] += c
            cost[i] += k
            esc[i] += e
    n = len(runs)
    return acc / n, cost / n, esc / n


def single_model(images, runs, which: str) -> tuple[np.ndarray, np.ndarray]:
    acc = np.zeros(len(images))
    cost = np.zeros(len(images))
    for run in runs:
        for i, img in enumerate(images):
            s = run[img]
            label, c = (s.cheap_label, s.cheap_cost) if which == "cheap" else (
                s.strong_label, s.strong_cost)
            acc[i] += label == s.truth
            cost[i] += c
    return acc / len(runs), cost / len(runs)


def bootstrap_ci(values: np.ndarray, idx: np.ndarray) -> tuple[float, float]:
    """95% percentile interval of the mean, given pre-drawn resample indices (n_boot, n)."""
    means = values[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def pareto_front(points: list[tuple[float, float]]) -> list[int]:
    """Indices of non-dominated points; lower cost and higher accuracy are better."""
    front = []
    for i, (ci, ai) in enumerate(points):
        dominated = any(
            cj <= ci and aj >= ai and (cj < ci or aj > ai)
            for j, (cj, aj) in enumerate(points) if j != i
        )
        if not dominated:
            front.append(i)
    return sorted(front, key=lambda i: points[i][0])


def choose_on_calibration(rows: list[dict], sonnet_cal_acc: float, tolerance: float) -> dict:
    """Cheapest policy whose calibration accuracy is within `tolerance` of Sonnet-only."""
    ok = [r for r in rows if r["cal_acc"] >= sonnet_cal_acc - tolerance]
    return min(ok, key=lambda r: (r["cal_cost"], -r["cal_acc"])) if ok else max(
        rows, key=lambda r: r["cal_acc"])


def paired_summary(images, runs, chosen: dict, idx: np.ndarray) -> dict:
    """Image-paired differences of the chosen policy vs each single model (95% intervals)."""
    acc, cost, esc = evaluate(images, runs, RouterConfig(chosen["lo"], chosen["hi"]))
    h_acc, h_cost = single_model(images, runs, "cheap")
    s_acc, s_cost = single_model(images, runs, "strong")
    out = {}
    for name, ref_acc, ref_cost in (("vs_sonnet", s_acc, s_cost), ("vs_haiku", h_acc, h_cost)):
        lo, hi = bootstrap_ci(acc - ref_acc, idx)
        out[name] = {"acc_diff": float((acc - ref_acc).mean()), "ci_lo": lo, "ci_hi": hi,
                     "cost_ratio": float(cost.mean() / ref_cost.mean())}
    mix = h_acc.mean() + esc.mean() * (s_acc.mean() - h_acc.mean())
    out["gain_over_random_mix_at_same_escalation"] = float(acc.mean() - mix)
    return out


def run_sweep(dbs, seed: int, n_boot: int, tolerance: float) -> dict:
    cal_images, cal_runs = load_runs(dbs, "calibration")
    ev_images, ev_runs = load_runs(dbs, "evaluation")
    rng = np.random.default_rng(seed)
    ev_idx = rng.integers(0, len(ev_images), size=(n_boot, len(ev_images)))

    rows = []
    for lo in GRID_LO:
        for hi in GRID_HI:
            if lo > hi:
                continue
            cfg = RouterConfig(lo, hi)
            a, c, e = evaluate(ev_images, ev_runs, cfg)
            ca, cc, _ = evaluate(cal_images, cal_runs, cfg)
            a_lo, a_hi = bootstrap_ci(a, ev_idx)
            c_lo, c_hi = bootstrap_ci(c, ev_idx)
            rows.append({"lo": lo, "hi": hi, "acc": a.mean(), "acc_lo": a_lo, "acc_hi": a_hi,
                         "cost": c.mean(), "cost_lo": c_lo, "cost_hi": c_hi,
                         "escalated": e.mean(), "cal_acc": ca.mean(), "cal_cost": cc.mean()})

    refs = {}
    for name, which in (("haiku_solo", "cheap"), ("sonnet_solo", "strong")):
        a, c = single_model(ev_images, ev_runs, which)
        ca, cc = single_model(cal_images, cal_runs, which)
        a_lo, a_hi = bootstrap_ci(a, ev_idx)
        refs[name] = {"acc": a.mean(), "acc_lo": a_lo, "acc_hi": a_hi, "cost": c.mean(),
                      "cal_acc": ca.mean(), "cal_cost": cc.mean()}

    chosen = choose_on_calibration(rows, refs["sonnet_solo"]["cal_acc"], tolerance)
    paired = paired_summary(ev_images, ev_runs, chosen, ev_idx)
    front = pareto_front([(r["cost"], r["acc"]) for r in rows])

    # run-to-run stability of the two single models (accuracy per recorded run)
    stability = {}
    for name, which in (("haiku_solo", "cheap"), ("sonnet_solo", "strong")):
        accs = [float(np.mean([(r[i].cheap_label if which == "cheap" else r[i].strong_label)
                               == r[i].truth for i in ev_images])) for r in ev_runs]
        flips = float(np.mean([
            (ev_runs[0][i].cheap_label if which == "cheap" else ev_runs[0][i].strong_label)
            != (ev_runs[1][i].cheap_label if which == "cheap" else ev_runs[1][i].strong_label)
            for i in ev_images])) if len(ev_runs) > 1 else None
        stability[name] = {"accuracy_per_run": accs, "label_flip_rate_run1_vs_run2": flips}

    return {"rows": rows, "refs": refs, "chosen": chosen, "front": front,
            "stability": stability, "paired": paired, "n_eval": len(ev_images),
            "n_cal": len(cal_images),
            "n_runs": len(ev_runs), "seed": seed, "n_boot": n_boot, "tolerance": tolerance,
            "v1": _v1_refs()}


def _v1_refs() -> dict:
    if not V1_DB.exists():
        return {}
    out = {}
    for name, which in (("haiku_v1", "cheap"), ("sonnet_v1", "strong")):
        conn = sqlite3.connect(V1_DB)
        prefix = "cheap" if which == "cheap" else "strong"
        acc, cost = conn.execute(
            "SELECT AVG(CASE WHEN (label_true='anomaly')=(label_pred='defective') THEN 1.0"
            " ELSE 0 END), AVG(cost_usd) FROM decisions WHERE split='evaluation'"
            " AND run_id LIKE ?", (f"{prefix}-%",)).fetchone()
        conn.close()
        out[name] = {"acc": acc, "cost": cost}
    return out


def write_csv(result: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = ["lo", "hi", "acc", "acc_lo", "acc_hi", "cost", "cost_lo", "cost_hi", "escalated",
            "cal_acc", "cal_cost", "on_pareto_front"]
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        front = set(result["front"])
        for i, r in enumerate(result["rows"]):
            w.writerow([f"{r[c]:.5f}" if isinstance(r[c], float) else r[c]
                        for c in cols[:-1]] + [int(i in front)])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("docs/pareto.png"))
    ap.add_argument("--runs", type=Path, nargs="+", default=list(DEFAULT_DBS))
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--tolerance", type=float, default=0.01,
                    help="calibration accuracy slack vs Sonnet-only when choosing a policy")
    args = ap.parse_args()

    result = run_sweep(args.runs, args.seed, args.boot, args.tolerance)
    write_csv(result, args.out.with_name("sweep_results.csv"))
    summary = {k: v for k, v in result.items() if k != "rows"}
    args.out.with_name("sweep_summary.json").write_text(
        json.dumps(summary, indent=2, default=float), encoding="utf-8")
    from eval.plot import draw_pareto, draw_simple

    draw_pareto(result, args.out)
    draw_simple(result, args.out.with_name("pareto_simple.png"))
    c = result["chosen"]
    print(f"policies={len(result['rows'])} front={len(result['front'])} runs={result['n_runs']}")
    print(f"chosen on calibration: lo={c['lo']} hi={c['hi']} -> eval acc={c['acc']:.3f} "
          f"[{c['acc_lo']:.3f},{c['acc_hi']:.3f}] cost/decision={c['cost']:.5f} "
          f"escalated={c['escalated']:.2f}")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
