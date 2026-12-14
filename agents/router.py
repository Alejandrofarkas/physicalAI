"""Router: decides, from the cheap agent's p_defective, whether to accept or escalate.

Policy (two thresholds, chosen on the calibration split):
    p < lo            -> accept "normal"
    p >= hi           -> accept "defective"
    lo <= p < hi      -> escalate to the verifier
    p unavailable     -> escalate (the cheap agent failed)
"""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass
from enum import StrEnum

log = logging.getLogger(__name__)


class Route(StrEnum):
    ACCEPT_NORMAL = "accept_normal"
    ACCEPT_DEFECTIVE = "accept_defective"
    ESCALATE = "escalate"


@dataclass(frozen=True)
class RouterConfig:
    lo: float = 0.15
    hi: float = 0.5
    budget_usd: float = 5.0

    def __post_init__(self) -> None:
        if not 0.0 <= self.lo <= self.hi <= 1.0:
            raise ValueError(f"need 0 <= lo <= hi <= 1, got lo={self.lo} hi={self.hi}")
        if self.budget_usd < 0:
            raise ValueError("budget_usd must be >= 0")


def route(p_defective: float | None, cfg: RouterConfig) -> tuple[Route, str]:
    """Return the routing action and a human-readable reason."""
    if p_defective is None:
        return Route.ESCALATE, "cheap agent returned no usable probability"
    if p_defective < cfg.lo:
        return Route.ACCEPT_NORMAL, f"p={p_defective:.2f} < lo={cfg.lo}"
    if p_defective >= cfg.hi:
        return Route.ACCEPT_DEFECTIVE, f"p={p_defective:.2f} >= hi={cfg.hi}"
    return Route.ESCALATE, f"lo={cfg.lo} <= p={p_defective:.2f} < hi={cfg.hi}"


class Budget:
    """Per-batch spending cap in USD. Reserve before a call, settle with the real cost after."""

    def __init__(self, cap_usd: float):
        self.cap = cap_usd
        self._committed = 0.0
        self.exhausted = False
        self._lock = threading.Lock()

    @property
    def spent(self) -> float:
        return self._committed

    def try_reserve(self, amount: float) -> bool:
        with self._lock:
            if self._committed + amount > self.cap:
                if not self.exhausted:
                    log.warning("Batch budget of %.2f USD reached (committed %.4f)",
                                self.cap, self._committed)
                self.exhausted = True
                return False
            self._committed += amount
            return True

    def settle(self, reserved: float, actual: float) -> None:
        with self._lock:
            self._committed += actual - reserved
