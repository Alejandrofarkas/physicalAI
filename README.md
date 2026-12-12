# physicalAI

Cost-aware multi-agent visual inspection: a cheap vision model classifies every part
by default, and a strong verifier is called only when confidence is low. A per-batch
budget caps spending. Main result: accuracy vs. cost curve across escalation thresholds.

> Status: early scaffolding. No agents yet.

## Structure

| Path | Purpose |
|---|---|
| `agents/` | Vision, verifier, router, reporter |
| `eval/` | Metrics and threshold sweeps |
| `api/` | FastAPI backend (later) |
| `web/` | Demo panel with replay mode (later) |
| `data/` | Download scripts only; images are never committed |
| `docs/` | Architecture and decisions |
| `tests/` | Tests |
| `settings.py` | Configuration from environment variables |

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
pip install -e ".[dev]"
cp .env.example .env          # fill in locally; never commit .env
pytest -q
ruff check .
```

Requires Python 3.11+.

## Dataset

Planned: [VisA](https://github.com/amazon-science/spot-diff) (Amazon), licensed
CC BY 4.0. Images are downloaded by script and not redistributed in this repo.
Attribution: Zou et al., "SPot-the-Difference Self-Supervised Pre-training for
Anomaly Detection and Segmentation", ECCV 2022.

## License

Code: MIT (see `LICENSE`). The dataset keeps its own license.
