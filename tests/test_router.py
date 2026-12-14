import logging
from pathlib import Path

import pytest

from agents.pipeline import EST_VERIFIER_USD, Pipeline
from agents.router import Budget, Route, RouterConfig, route
from agents.vision import Decision

CFG = RouterConfig(lo=0.15, hi=0.5, budget_usd=5.0)


# ---- route(): thresholds, boundaries -------------------------------------------------------
def test_below_lo_is_normal():
    assert route(0.14, CFG)[0] is Route.ACCEPT_NORMAL


def test_exactly_lo_is_escalated():
    assert route(0.15, CFG)[0] is Route.ESCALATE


def test_just_below_hi_is_escalated():
    assert route(0.499, CFG)[0] is Route.ESCALATE


def test_exactly_hi_is_defective():
    assert route(0.5, CFG)[0] is Route.ACCEPT_DEFECTIVE


def test_missing_probability_escalates():
    action, reason = route(None, CFG)
    assert action is Route.ESCALATE and "no usable" in reason


def test_equal_thresholds_leave_no_escalation_band():
    cfg = RouterConfig(lo=0.3, hi=0.3)
    assert route(0.29, cfg)[0] is Route.ACCEPT_NORMAL
    assert route(0.3, cfg)[0] is Route.ACCEPT_DEFECTIVE


def test_invalid_config_rejected():
    with pytest.raises(ValueError):
        RouterConfig(lo=0.6, hi=0.4)
    with pytest.raises(ValueError):
        RouterConfig(lo=-0.1, hi=0.5)


# ---- Budget ---------------------------------------------------------------------------------
def test_budget_reserve_settle_and_exhaustion(caplog):
    b = Budget(1.0)
    assert b.try_reserve(0.6)
    b.settle(0.6, 0.4)
    assert abs(b.spent - 0.4) < 1e-9
    assert b.try_reserve(0.6)  # exactly reaching the cap is allowed
    with caplog.at_level(logging.WARNING):
        assert not b.try_reserve(0.01)
        assert not b.try_reserve(0.01)
    assert b.exhausted
    assert sum("budget" in r.message.lower() for r in caplog.records) == 1  # warns once


# ---- Pipeline with fake agents ---------------------------------------------------------------
class FakeAgent:
    def __init__(self, p=None, label=None, cost=0.001):
        self.p, self.label, self.cost, self.calls = p, label, cost, 0

    def classify(self, path, obj):
        self.calls += 1
        return Decision(self.label, None, 100, 10, 0.5, self.cost, "end_turn", None, self.p)


ROW = {"image": "candle/x.JPG", "object": "candle", "split": "evaluation", "label": "anomaly"}


def _pipe(vision, verifier, budget=5.0):
    return Pipeline(vision, verifier, RouterConfig(0.15, 0.5, budget), Budget(budget), Path("."))


def test_confident_case_never_calls_verifier():
    ver = FakeAgent(label="defective", cost=0.01)
    d = _pipe(FakeAgent(p=0.05, label="normal"), ver).process(ROW)
    assert d.final_label == "normal" and d.agents == "vision" and ver.calls == 0
    assert abs(d.cost_usd - 0.001) < 1e-9


def test_doubtful_case_goes_to_verifier_and_costs_add_up():
    ver = FakeAgent(label="defective", cost=0.01)
    d = _pipe(FakeAgent(p=0.3, label="normal"), ver).process(ROW)
    assert d.final_label == "defective" and d.agents == "vision+verifier"
    assert d.verifier_label == "defective" and "lo=" in d.reason
    assert abs(d.cost_usd - 0.011) < 1e-9 and d.tokens_in == 200


def test_budget_exhausted_keeps_cheap_decision_and_flags_it():
    ver = FakeAgent(label="defective")
    pipe = _pipe(FakeAgent(p=0.3, label="normal"), ver, budget=EST_VERIFIER_USD / 2)
    d = pipe.process(ROW)
    assert ver.calls == 0 and d.budget_blocked and d.agents == "vision"
    assert d.final_label == "normal" and "budget exhausted" in d.reason


def test_budget_exhausted_before_inspection_skips_image():
    pipe = _pipe(FakeAgent(p=0.3, label="normal"), FakeAgent(), budget=0.0)
    d = pipe.process(ROW)
    assert d.route == "skipped" and d.final_label is None and d.agents == "none"


def test_vision_failure_escalates_and_verifier_decides():
    vision = FakeAgent(p=None, label=None)
    d = _pipe(vision, FakeAgent(label="defective")).process(ROW)
    assert d.agents == "vision+verifier" and d.final_label == "defective"


def test_verifier_failure_falls_back_to_cheap_label():
    d = _pipe(FakeAgent(p=0.3, label="normal"), FakeAgent(label=None)).process(ROW)
    assert d.final_label == "normal" and "verifier failed" in d.reason
