"""Start the panel.

    python -m api.main --mode replay        # offline, no API key, no cost
    python -m api.main --mode live          # calls the API (capped budget), needs data/raw
"""

from __future__ import annotations

import argparse
import threading
import webbrowser

import uvicorn

from api.app import create_app
from settings import load_dotenv, load_settings


def build_live_factory():
    import anthropic

    from agents.pipeline import Pipeline
    from agents.router import Budget
    from agents.verifier import VerifierAgent
    from agents.vision import VisionAgent
    from eval.baseline import RAW

    st = load_settings()
    if not (st.anthropic_api_key and st.cheap_model and st.strong_model):
        raise SystemExit("Live mode needs ANTHROPIC_API_KEY, CHEAP_MODEL and STRONG_MODEL in .env")
    client = anthropic.Anthropic()
    vision = VisionAgent(client, st.cheap_model, prompt_version="v2")
    verifier = VerifierAgent(client, st.strong_model, prompt_version="v2")

    def factory(cfg):
        return Pipeline(vision, verifier, cfg, Budget(cfg.budget_usd), RAW)

    return factory


def main() -> None:
    load_dotenv()
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["replay", "live"], default="replay")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--budget", type=float, default=1.0, help="USD cap for a live session")
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()

    factory = build_live_factory() if args.mode == "live" else None
    app = create_app(args.mode, factory, args.budget)
    url = f"http://{args.host}:{args.port}/"
    if not args.no_browser:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    print(f"Panel en {url}  (modo {args.mode})")
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
