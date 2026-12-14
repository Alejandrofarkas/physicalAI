"""Orchestrator: vision -> router -> (verifier) -> final decision, within a batch budget."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from agents.router import Budget, Route, RouterConfig, route

EST_VISION_USD = 0.0005  # reserved before a cheap call, then settled with the real cost
EST_VERIFIER_USD = 0.006  # reserved before a strong call, then settled with the real cost


@dataclass
class FinalDecision:
    image: str
    object: str
    split: str
    label_true: str
    final_label: str | None
    agents: str  # "none" | "vision" | "vision+verifier"
    route: str
    reason: str
    p_cheap: float | None
    verifier_label: str | None
    budget_blocked: bool
    cost_usd: float
    tokens_in: int
    tokens_out: int
    latency_s: float
    error: str | None = None


def _label_from_p(p: float | None) -> str | None:
    return None if p is None else ("defective" if p >= 0.5 else "normal")


class Pipeline:
    def __init__(self, vision, verifier, cfg: RouterConfig, budget: Budget, raw: Path):
        self.vision, self.verifier, self.cfg, self.budget, self.raw = (
            vision, verifier, cfg, budget, raw)

    def process(self, row: dict) -> FinalDecision:
        base = dict(image=row["image"], object=row["object"], split=row["split"],
                    label_true=row["label"])
        if not self.budget.try_reserve(EST_VISION_USD):
            return FinalDecision(**base, final_label=None, agents="none", route="skipped",
                                 reason="batch budget exhausted before inspection",
                                 p_cheap=None, verifier_label=None, budget_blocked=True,
                                 cost_usd=0.0, tokens_in=0, tokens_out=0, latency_s=0.0)
        path = self.raw / row["image"]
        v = self.vision.classify(path, row["object"])
        self.budget.settle(EST_VISION_USD, v.cost_usd)
        cost, tin, tout, lat = v.cost_usd, v.tokens_in, v.tokens_out, v.latency_s

        action, reason = route(v.p_defective, self.cfg)
        if action is Route.ACCEPT_NORMAL:
            return self._done(base, "normal", "vision", action, reason, v, None, False,
                              cost, tin, tout, lat)
        if action is Route.ACCEPT_DEFECTIVE:
            return self._done(base, "defective", "vision", action, reason, v, None, False,
                              cost, tin, tout, lat)

        if not self.budget.try_reserve(EST_VERIFIER_USD):
            return self._done(base, _label_from_p(v.p_defective), "vision", action,
                              reason + "; budget exhausted, kept cheap decision", v, None, True,
                              cost, tin, tout, lat)
        s = self.verifier.classify(path, row["object"])
        self.budget.settle(EST_VERIFIER_USD, s.cost_usd)
        final = s.label if s.label is not None else _label_from_p(v.p_defective)
        if s.label is None:
            reason += "; verifier failed, kept cheap decision"
        return self._done(base, final, "vision+verifier", action, reason, v, s.label, False,
                          cost + s.cost_usd, tin + s.tokens_in, tout + s.tokens_out,
                          lat + s.latency_s)

    @staticmethod
    def _done(base, final, agents, action, reason, v, verifier_label, blocked,
              cost, tin, tout, lat) -> FinalDecision:
        return FinalDecision(**base, final_label=final, agents=agents, route=action.value,
                             reason=reason, p_cheap=v.p_defective,
                             verifier_label=verifier_label, budget_blocked=blocked,
                             cost_usd=cost, tokens_in=tin, tokens_out=tout, latency_s=lat,
                             error=v.error)
