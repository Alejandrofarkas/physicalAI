import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from agents.pipeline import Pipeline
from agents.router import Budget
from agents.vision import Decision
from api.app import create_app
from eval.export_replay import pick_pieces


class FakeAgent:
    def __init__(self, p, label, cost):
        self.p, self.label, self.cost = p, label, cost

    def classify(self, path, obj):
        return Decision(self.label, None, 100, 10, 0.5, self.cost, "end_turn", None, self.p)


def _factory(p=0.3):
    def make(cfg):
        return Pipeline(FakeAgent(p, "normal", 0.001), FakeAgent(0.9, "defective", 0.01), cfg,
                        Budget(cfg.budget_usd), Path("data/raw"))
    return make


def test_replay_mode_serves_config_and_bundle():
    client = TestClient(create_app("replay"))
    assert client.get("/api/config").json() == {"mode": "replay", "live_ready": False}
    data = client.get("/api/replay").json()
    assert len(data["pieces"]) == 60 and len(data["all"]) == 600
    assert client.get("/").status_code == 200  # the page itself


def test_replay_mode_refuses_live_endpoints():
    client = TestClient(create_app("replay"))
    assert client.post("/api/live/next").status_code == 409
    assert client.get("/api/live/image/candle/x.JPG").status_code == 409


def test_invalid_mode_rejected():
    with pytest.raises(ValueError):
        create_app("turbo")


def test_live_mode_runs_pipeline_once_per_piece_and_shares_budget():
    client = TestClient(create_app("live", _factory(), budget_usd=1.0))
    assert client.get("/api/config").json()["live_ready"] is True
    first = client.post("/api/live/next?lo=0.2&hi=0.5").json()
    second = client.post("/api/live/next?lo=0.2&hi=0.5").json()
    assert first["index"] == 1 and second["index"] == 2
    assert first["agents"] == "vision+verifier" and first["final_label"] == "defective"
    assert second["spent_usd"] > first["spent_usd"]  # one budget across the session
    assert first["image_url"].startswith("/api/live/image/")


def test_live_mode_rejects_bad_thresholds():
    client = TestClient(create_app("live", _factory()))
    assert client.post("/api/live/next?lo=0.9&hi=0.1").status_code == 422


def test_live_image_blocks_path_traversal():
    client = TestClient(create_app("live", _factory()))
    assert client.get("/api/live/image/..%2F..%2Fpyproject.toml").status_code in (404, 422)
    assert client.get("/api/live/image/does/not/exist.jpg").status_code == 404


# ---- replay bundle -----------------------------------------------------------------------
def test_committed_bundle_is_consistent():
    root = Path("web/replay")
    bundle = json.loads((root / "replay.json").read_text(encoding="utf-8"))
    assert bundle["meta"]["n_eval"] == len(bundle["all"]) == 600
    assert all(len(row["r"]) == bundle["meta"]["runs"] for row in bundle["all"])
    for piece in bundle["pieces"]:
        assert (root / piece["image"]).is_file()
    assert (root / "ATRIBUCION.md").is_file()  # CC BY 4.0 requires attribution


def test_pick_pieces_is_stratified_and_seeded():
    details = {}
    for obj in ("candle", "capsules", "cashew", "chewinggum"):
        for truth in ("defective", "normal"):
            for i in range(30):
                details[f"{obj}/{truth}/{i}"] = {"object": obj, "truth": truth}
    a = pick_pieces(sorted(details), details, 15, seed=1)
    assert a == pick_pieces(sorted(details), details, 15, seed=1)
    assert len(a) == 60 and len(set(a)) == 60
    per = {}
    for img in a:
        key = (details[img]["object"], details[img]["truth"])
        per[key] = per.get(key, 0) + 1
    assert per[("candle", "defective")] == 8 and per[("candle", "normal")] == 7
