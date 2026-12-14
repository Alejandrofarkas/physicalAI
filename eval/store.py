"""SQLite log of every decision (one row per image per run)."""

from __future__ import annotations

import sqlite3
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS decisions (
    run_id TEXT NOT NULL,
    model TEXT NOT NULL,
    object TEXT NOT NULL,
    split TEXT NOT NULL,
    image TEXT NOT NULL,
    label_true TEXT NOT NULL,
    label_pred TEXT,
    confidence REAL,
    tokens_in INTEGER NOT NULL,
    tokens_out INTEGER NOT NULL,
    latency_s REAL NOT NULL,
    cost_usd REAL NOT NULL,
    stop_reason TEXT,
    error TEXT,
    p_defective REAL,
    PRIMARY KEY (run_id, image)
)
"""


def connect(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, check_same_thread=False)  # writes are guarded by a lock
    conn.execute(SCHEMA)
    return conn


def done_images(conn: sqlite3.Connection, run_id: str) -> set[str]:
    rows = conn.execute("SELECT image FROM decisions WHERE run_id=? AND error IS NULL", (run_id,))
    return {r[0] for r in rows}


def spent_usd(conn: sqlite3.Connection, run_id: str) -> float:
    row = conn.execute("SELECT COALESCE(SUM(cost_usd),0) FROM decisions WHERE run_id=?", (run_id,))
    return float(row.fetchone()[0])


def save(conn: sqlite3.Connection, run_id: str, model: str, row: dict, d) -> None:
    conn.execute(
        "INSERT OR REPLACE INTO decisions VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (run_id, model, row["object"], row["split"], row["image"], row["label"],
         d.label, d.confidence, d.tokens_in, d.tokens_out, d.latency_s, d.cost_usd,
         d.stop_reason, d.error, d.p_defective),
    )
    conn.commit()
