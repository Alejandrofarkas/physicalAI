"""Reporter agent: logs every final decision to SQLite and aggregates batch metrics."""

from __future__ import annotations

import sqlite3
import statistics
from dataclasses import asdict, fields
from pathlib import Path

from agents.pipeline import FinalDecision

COLUMNS = [f.name for f in fields(FinalDecision)]
SCHEMA = (
    "CREATE TABLE IF NOT EXISTS routed (run_id TEXT NOT NULL, "
    + ", ".join(f"{c} {'REAL' if c in ('cost_usd', 'latency_s', 'p_cheap') else 'TEXT'}"
                for c in COLUMNS)
    + ", PRIMARY KEY (run_id, image))"
)


def connect(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, check_same_thread=False)
    conn.execute(SCHEMA)
    return conn


def log_decision(conn: sqlite3.Connection, run_id: str, d: FinalDecision) -> None:
    data = asdict(d)
    conn.execute(
        f"INSERT OR REPLACE INTO routed VALUES (?{',?' * len(COLUMNS)})",
        (run_id, *[data[c] for c in COLUMNS]),
    )
    conn.commit()


def summarise(decisions: list[FinalDecision]) -> dict:
    done = [d for d in decisions if d.final_label is not None]
    n = len(decisions)
    correct = sum(
        d.final_label == ("defective" if d.label_true == "anomaly" else "normal") for d in done
    )
    total = sum(d.cost_usd for d in decisions)
    lat = sorted(d.latency_s for d in done) or [0.0]
    return {
        "images": n,
        "decided": len(done),
        "skipped_by_budget": sum(d.route == "skipped" for d in decisions),
        "accuracy_on_all": correct / n if n else 0.0,
        "escalated_pct": sum(d.agents == "vision+verifier" for d in decisions) / n if n else 0.0,
        "budget_blocked": sum(d.budget_blocked for d in decisions),
        "total_usd": total,
        "usd_per_decision": total / n if n else 0.0,
        "usd_per_correct": total / correct if correct else 0.0,
        "latency_median_s": statistics.median(lat),
        "latency_p95_s": lat[min(len(lat) - 1, round(0.95 * (len(lat) - 1)))],
    }
