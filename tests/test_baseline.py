import sqlite3
from types import SimpleNamespace

from agents.vision import VisionAgent, cost_usd, parse_reply
from eval import baseline, store
from eval.report import summarise


def test_parse_reply_variants():
    assert parse_reply('{"label": "defective", "confidence": 0.9}') == ("defective", 0.9)
    assert parse_reply('Sure: {"label":"normal","confidence":1.7}') == ("normal", 1.0)
    assert parse_reply("no json here") == (None, None)
    assert parse_reply('{"label": "maybe"}') == (None, None)


def test_cost_usd_haiku():
    assert abs(cost_usd("claude-haiku-5-5", 1_000_000, 1_000_000) - 0.60) < 1e-9


class FakeClient:
    def __init__(self):
        self.messages = self
        self.calls = 0

    def create(self, **kwargs):
        self.calls += 1
        text = '{"label": "defective", "confidence": 0.8}'
        return SimpleNamespace(
            content=[SimpleNamespace(type="text", text=text)],
            usage=SimpleNamespace(input_tokens=1000, output_tokens=20),
            stop_reason="end_turn",
        )


def _rows(tmp_path):
    from PIL import Image
    rows = []
    for i, label in enumerate(["normal", "anomaly", "anomaly"]):
        p = tmp_path / f"{i}.jpg"
        Image.new("RGB", (50, 50)).save(p)
        rows.append({"object": "x", "split": "evaluation", "label": label, "image": f"{i}.jpg"})
    return rows


def test_run_logs_resumes_and_respects_budget(tmp_path, monkeypatch):
    monkeypatch.setattr(baseline, "RAW", tmp_path)
    conn = store.connect(tmp_path / "db.sqlite")
    client = FakeClient()
    agent = VisionAgent(client, "claude-haiku-5-5")
    rows = _rows(tmp_path)
    res = baseline.run(agent, rows, conn, "r", budget_usd=10, workers=1)
    assert res["done"] == 3 and client.calls == 3
    baseline.run(agent, rows, conn, "r", budget_usd=10, workers=1)  # resume: nothing new
    assert client.calls == 3
    s = summarise(conn)[0]
    assert abs(s["accuracy"] - 2 / 3) < 1e-9  # normal row predicted defective is wrong

    conn2 = store.connect(tmp_path / "db2.sqlite")
    res2 = baseline.run(agent, rows, conn2, "r2", budget_usd=0.0, workers=1)
    assert res2["done"] == 0 and res2["budget_hit"]
    assert isinstance(conn2, sqlite3.Connection)


def test_parse_reply_v2():
    from agents.vision import parse_reply_v2

    assert parse_reply_v2('{"p_defective": 85}') == ("defective", 0.85, 0.85)
    label, conf, p = parse_reply_v2('{"p_defective": 20}')
    assert label == "normal" and abs(conf - 0.8) < 1e-9 and p == 0.2
    assert parse_reply_v2("nothing") == (None, None, None)
    assert parse_reply_v2('{"p_defective": 250}')[2] == 1.0
