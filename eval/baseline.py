"""Run one model alone over the subset manifest and log every decision to SQLite.

    python -m eval.baseline --model cheap --split calibration --limit 4
    python -m eval.baseline --model strong
"""

from __future__ import annotations

import argparse
import csv
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from agents.vision import VisionAgent
from eval import store
from settings import load_dotenv, load_settings

MANIFEST = Path("eval/manifests/subset.csv")
DB = Path("eval/results/baseline.sqlite")
RAW = Path("data/raw")


def load_manifest(path: Path = MANIFEST, split: str = "all") -> list[dict]:
    with open(path, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    return [r for r in rows if split == "all" or r["split"] == split]


def run(agent: VisionAgent, rows: list[dict], conn, run_id: str, budget_usd: float,
        workers: int = 4) -> dict:
    """Classify rows not yet done; stop submitting once the budget is reached."""
    todo = [r for r in rows if r["image"] not in store.done_images(conn, run_id)]
    lock = threading.Lock()
    state = {"spent": store.spent_usd(conn, run_id), "stopped": False, "done": 0}

    def work(row: dict) -> None:
        with lock:
            if state["spent"] >= budget_usd:
                state["stopped"] = True
                return
        decision = agent.classify(RAW / row["image"], row["object"])
        with lock:
            state["spent"] += decision.cost_usd
            store.save(conn, run_id, agent.model, row, decision)
            state["done"] += 1

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(work, todo))
    return {"requested": len(todo), "done": state["done"], "spent_usd": state["spent"],
            "budget_hit": state["stopped"]}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["cheap", "strong"], required=True)
    parser.add_argument("--split", choices=["calibration", "evaluation", "all"], default="all")
    parser.add_argument("--limit", type=int, default=0, help="first N rows only (smoke test)")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--prompt", choices=["v1", "v2"], default="v1")
    parser.add_argument("--db", type=Path, default=None)
    args = parser.parse_args()

    load_dotenv()
    settings = load_settings()
    model_id = settings.cheap_model if args.model == "cheap" else settings.strong_model
    if not settings.anthropic_api_key or not model_id:
        raise SystemExit("Set ANTHROPIC_API_KEY, CHEAP_MODEL and STRONG_MODEL in .env")

    import anthropic

    agent = VisionAgent(anthropic.Anthropic(), model_id, prompt_version=args.prompt)
    rows = load_manifest(split=args.split)
    if args.limit:
        rows = rows[: args.limit]
    db = args.db or (DB if args.prompt == "v1" else DB.with_name("baseline_v2.sqlite"))
    conn = store.connect(db)
    run_id = f"{args.model}-{model_id}"
    summary = run(agent, rows, conn, run_id, settings.budget_usd_per_batch, args.workers)
    print(run_id, summary)


if __name__ == "__main__":
    main()
