"""Replay agent: serves previously recorded model decisions, with no network and no cost."""

from __future__ import annotations

import sqlite3
from pathlib import Path

from agents.vision import Decision


class ReplayAgent:
    """Looks up a recorded decision by image path. `run_prefix` is "cheap" or "strong"."""

    def __init__(self, db: Path, run_prefix: str, raw: Path):
        self.raw = raw
        self.model = f"replay-{run_prefix}"
        conn = sqlite3.connect(db)
        rows = conn.execute(
            "SELECT image, label_pred, confidence, tokens_in, tokens_out, latency_s, cost_usd,"
            " stop_reason, error, p_defective FROM decisions WHERE run_id LIKE ?",
            (f"{run_prefix}-%",),
        ).fetchall()
        conn.close()
        self._by_image = {r[0]: Decision(*r[1:]) for r in rows}

    def classify(self, image_path: Path, object_name: str) -> Decision:
        key = Path(image_path).resolve().relative_to(self.raw.resolve()).as_posix()
        try:
            return self._by_image[key]
        except KeyError:
            raise KeyError(f"no recorded decision for {key}") from None
