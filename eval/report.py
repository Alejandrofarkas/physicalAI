"""Summarise a baseline database: accuracy, cost, tokens and latency per run."""

from __future__ import annotations

import sqlite3
import statistics
import sys
from pathlib import Path


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, round(p * (len(ordered) - 1)))
    return ordered[idx]


def summarise(conn: sqlite3.Connection, split: str | None = None) -> list[dict]:
    q = ("SELECT run_id, label_true, label_pred, confidence, tokens_in, tokens_out, latency_s,"
         " cost_usd, error FROM decisions")
    args: tuple = ()
    if split:
        q += " WHERE split=?"
        args = (split,)
    runs: dict[str, list[tuple]] = {}
    for row in conn.execute(q, args):
        runs.setdefault(row[0], []).append(row)
    out = []
    for run_id, rows in sorted(runs.items()):
        n = len(rows)
        truth = ["defective" if r[1] == "anomaly" else "normal" for r in rows]
        correct = [r[2] == t for r, t in zip(rows, truth, strict=True)]
        defects = [i for i, t in enumerate(truth) if t == "defective"]
        goods = [i for i, t in enumerate(truth) if t == "normal"]
        total_cost = sum(r[7] for r in rows)
        lat = [r[6] for r in rows if r[6] > 0]
        out.append({
            "run": run_id, "n": n, "errors": sum(1 for r in rows if r[8]),
            "accuracy": sum(correct) / n,
            "recall_defective": sum(correct[i] for i in defects) / max(1, len(defects)),
            "specificity_normal": sum(correct[i] for i in goods) / max(1, len(goods)),
            "total_usd": total_cost, "usd_per_decision": total_cost / n,
            "usd_per_correct": total_cost / max(1, sum(correct)),
            "tokens_in_mean": statistics.fmean(r[4] for r in rows),
            "tokens_out_mean": statistics.fmean(r[5] for r in rows),
            "latency_median_s": statistics.median(lat) if lat else 0.0,
            "latency_p95_s": percentile(lat, 0.95),
        })
    return out


def render(summaries: list[dict]) -> str:
    cols = list(summaries[0]) if summaries else []
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for s in summaries:
        lines.append("| " + " | ".join(f"{v:.4f}" if isinstance(v, float) else str(v)
                                         for v in s.values()) + " |")
    return "\n".join(lines)


if __name__ == "__main__":
    db = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("eval/results/baseline.sqlite")
    split = sys.argv[2] if len(sys.argv) > 2 else None
    print(render(summarise(sqlite3.connect(db), split)))


def auc(conn: sqlite3.Connection, split: str | None = None) -> dict[str, float]:
    """Rank AUC of p_defective separating defective from normal images, per run."""
    q = "SELECT run_id, label_true, p_defective FROM decisions WHERE p_defective IS NOT NULL"
    args: tuple = ()
    if split:
        q += " AND split=?"
        args = (split,)
    by_run: dict[str, tuple[list[float], list[float]]] = {}
    for run_id, truth, p in conn.execute(q, args):
        pos, neg = by_run.setdefault(run_id, ([], []))
        (pos if truth == "anomaly" else neg).append(p)
    result = {}
    for run_id, (pos, neg) in by_run.items():
        if pos and neg:
            wins = sum((a > b) + 0.5 * (a == b) for a in pos for b in neg)
            result[run_id] = wins / (len(pos) * len(neg))
    return result
