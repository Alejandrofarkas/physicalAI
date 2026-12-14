import agents
import api
import eval as eval_pkg
from settings import load_settings


def test_packages_import():
    assert agents and api and eval_pkg


def test_settings_defaults_without_env(monkeypatch):
    for name in (
        "ANTHROPIC_API_KEY",
        "CHEAP_MODEL",
        "STRONG_MODEL",
        "ESCALATION_THRESHOLD",
        "BUDGET_USD_PER_BATCH",
    ):
        monkeypatch.delenv(name, raising=False)
    s = load_settings()
    assert s.anthropic_api_key is None
    assert s.escalation_threshold == 0.8
    assert s.budget_usd_per_batch == 5.0


def test_settings_read_env(monkeypatch):
    monkeypatch.setenv("ESCALATION_THRESHOLD", "0.65")
    assert load_settings().escalation_threshold == 0.65
