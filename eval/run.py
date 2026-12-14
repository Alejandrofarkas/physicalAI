"""Run the full multi-agent pipeline (vision -> router -> verifier) over the subset.

    python -m eval.run --source replay --lo 0.15 --hi 0.5        # no network, no cost
    python -m eval.run --source live --split evaluation          # calls the API, capped budget
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from agents import reporter
from agents.pipeline import FinalDecision, Pipeline
from agents.replay import ReplayAgent
from agents.router import Budget, RouterConfig
from agents.verifier import VerifierAgent
from agents.vision import VisionAgent
from eval.baseline import MANIFEST, RAW, load_manifest
from settings import load_dotenv, load_settings

REPLAY_DB = Path("eval/results/baseline_v2.sqlite")
ROUTER_DB = Path("eval/results/router.sqlite")


def run_batch(pipeline: Pipeline, rows: list[dict], conn, run_id: str,
              workers: int = 4) -> list[FinalDecision]:
    lock = threading.Lock()

    def work(row: dict) -> FinalDecision:
        d = pipeline.process(row)
        with lock:
            reporter.log_decision(conn, run_id, d)
        return d

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(work, rows))


def main() -> None:
    load_dotenv()
    st = load_settings()
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["replay", "live"], default="replay")
    ap.add_argument("--split", choices=["calibration", "evaluation", "all"], default="evaluation")
    ap.add_argument("--lo", type=float, default=st.escalation_lo)
    ap.add_argument("--hi", type=float, default=st.escalation_hi)
    ap.add_argument("--budget", type=float, default=st.budget_usd_per_batch, help="USD per batch")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=7, help="seed for shuffling the image order")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--db", type=Path, default=ROUTER_DB)
    args = ap.parse_args()
    logging.basicConfig(level=logging.WARNING)

    cfg = RouterConfig(args.lo, args.hi, args.budget)
    if args.source == "replay":
        vision = ReplayAgent(REPLAY_DB, "cheap", RAW)
        verifier = ReplayAgent(REPLAY_DB, "strong", RAW)
    else:
        if not (st.anthropic_api_key and st.cheap_model and st.strong_model):
            raise SystemExit("Set ANTHROPIC_API_KEY, CHEAP_MODEL and STRONG_MODEL in .env")
        import anthropic

        client = anthropic.Anthropic()
        vision = VisionAgent(client, st.cheap_model, prompt_version="v2")
        verifier = VerifierAgent(client, st.strong_model, prompt_version="v2")

    rows = load_manifest(MANIFEST, args.split)
    random.Random(args.seed).shuffle(rows)  # a low budget must not skip whole objects
    if args.limit:
        rows = rows[: args.limit]
    pipeline = Pipeline(vision, verifier, cfg, Budget(cfg.budget_usd), RAW)
    conn = reporter.connect(args.db)
    run_id = f"{args.source}-lo{cfg.lo}-hi{cfg.hi}-{args.split}"
    decisions = run_batch(pipeline, rows, conn, run_id, args.workers)
    print(run_id)
    print(json.dumps(reporter.summarise(decisions), indent=2))


if __name__ == "__main__":
    main()
