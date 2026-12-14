"""FastAPI app: serves the web panel and, in live mode, runs the real pipeline per piece.

Replay mode needs no network and no API key: the page works from web/replay/replay.json.
"""

from __future__ import annotations

import json
import random
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from agents.pipeline import Pipeline
from agents.router import Budget, RouterConfig
from eval.baseline import MANIFEST, RAW, load_manifest

WEB = Path("web")


class LiveSession:
    """Serves one piece at a time from the evaluation manifest through the live pipeline."""

    def __init__(self, make_pipeline: Callable[[RouterConfig], Pipeline], budget_usd: float,
                 seed: int = 7):
        self.make_pipeline = make_pipeline
        self.budget_usd = budget_usd
        self.rows = load_manifest(MANIFEST, "evaluation")
        random.Random(seed).shuffle(self.rows)
        self.budget = Budget(budget_usd)
        self.next_index = 0

    def next_piece(self, lo: float, hi: float) -> dict:
        if self.next_index >= len(self.rows):
            raise HTTPException(status_code=404, detail="no more pieces")
        row = self.rows[self.next_index]
        self.next_index += 1
        cfg = RouterConfig(lo, hi, self.budget_usd)
        pipeline = self.make_pipeline(cfg)
        pipeline.budget = self.budget  # one budget for the whole session
        d = asdict(pipeline.process(row))
        d["image_url"] = f"/api/live/image/{row['image']}"
        d["index"] = self.next_index
        d["total"] = len(self.rows)
        d["budget_usd"] = self.budget_usd
        d["spent_usd"] = self.budget.spent
        return d


def create_app(mode: str = "replay", live_pipeline_factory: Callable | None = None,
               budget_usd: float = 1.0, web_dir: Path = WEB) -> FastAPI:
    if mode not in ("replay", "live"):
        raise ValueError("mode must be 'replay' or 'live'")
    app = FastAPI(title="physicalAI panel")
    session = LiveSession(live_pipeline_factory, budget_usd) if (
        mode == "live" and live_pipeline_factory) else None

    @app.get("/api/config")
    def config() -> dict:
        return {"mode": mode, "live_ready": session is not None}

    @app.get("/api/replay")
    def replay() -> JSONResponse:
        path = web_dir / "replay" / "replay.json"
        if not path.exists():
            raise HTTPException(status_code=404, detail="run `python -m eval.export_replay`")
        return JSONResponse(content=json.loads(path.read_text(encoding="utf-8")))

    @app.post("/api/live/next")
    def live_next(lo: float = 0.2, hi: float = 0.5) -> dict:
        if session is None:
            raise HTTPException(status_code=409, detail="live mode is not enabled")
        try:
            return session.next_piece(lo, hi)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.get("/api/live/image/{path:path}")
    def live_image(path: str) -> FileResponse:
        if session is None:
            raise HTTPException(status_code=409, detail="live mode is not enabled")
        target = (RAW / path).resolve()
        if not target.is_relative_to(RAW.resolve()) or not target.is_file():
            raise HTTPException(status_code=404, detail="image not found")
        return FileResponse(target)

    if web_dir.exists():
        app.mount("/", StaticFiles(directory=web_dir, html=True), name="web")
    return app
