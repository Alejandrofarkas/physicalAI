import numpy as np

from agents.router import RouterConfig
from eval.sweep import (
    Sample,
    bootstrap_ci,
    choose_on_calibration,
    decide,
    evaluate,
    pareto_front,
)


def test_pareto_front_drops_dominated_points():
    pts = [(1.0, 0.80), (2.0, 0.90), (1.5, 0.78), (3.0, 0.90), (0.5, 0.70)]
    # (1.5, .78) is dominated by (1.0, .80); (3.0, .90) by (2.0, .90)
    assert pareto_front(pts) == [4, 0, 1]


def test_pareto_front_keeps_ties_that_are_not_dominated():
    assert pareto_front([(1.0, 0.8), (1.0, 0.8)]) == [0, 1]


def _s(truth, p, cheap, strong, cc=0.1, sc=1.0):
    return Sample(truth, p, cheap, cc, strong, sc)


def test_decide_accepts_without_paying_for_the_verifier():
    cfg = RouterConfig(0.15, 0.5)
    assert decide(_s("normal", 0.05, "normal", "defective"), cfg) == (True, 0.1, False)
    assert decide(_s("defective", 0.9, "defective", "normal"), cfg) == (True, 0.1, False)


def test_decide_escalates_in_the_band_and_uses_strong_label():
    cfg = RouterConfig(0.15, 0.5)
    ok, cost, esc = decide(_s("defective", 0.3, "normal", "defective"), cfg)
    assert ok and abs(cost - 1.1) < 1e-9 and esc
    assert decide(_s("defective", 0.3, "defective", "normal"), cfg)[0] is False


def test_decide_falls_back_to_cheap_when_strong_label_missing():
    cfg = RouterConfig(0.15, 0.5)
    assert decide(_s("normal", 0.3, "normal", None), cfg)[0] is True


def test_evaluate_averages_over_runs():
    run_a = {"i": _s("defective", 0.3, "normal", "defective")}
    run_b = {"i": _s("defective", 0.3, "normal", "normal")}
    acc, cost, esc = evaluate(["i"], [run_a, run_b], RouterConfig(0.15, 0.5))
    assert acc[0] == 0.5 and esc[0] == 1.0 and abs(cost[0] - 1.1) < 1e-9


def test_bootstrap_is_reproducible_and_brackets_the_mean():
    values = np.array([0, 1, 1, 1, 0, 1, 1, 1, 1, 0], dtype=float)
    idx1 = np.random.default_rng(7).integers(0, 10, size=(500, 10))
    idx2 = np.random.default_rng(7).integers(0, 10, size=(500, 10))
    lo, hi = bootstrap_ci(values, idx1)
    assert (lo, hi) == bootstrap_ci(values, idx2)
    assert lo <= values.mean() <= hi


def test_choose_on_calibration_picks_cheapest_within_tolerance():
    rows = [{"cal_acc": 0.90, "cal_cost": 3.0}, {"cal_acc": 0.89, "cal_cost": 1.0},
            {"cal_acc": 0.80, "cal_cost": 0.1}]
    assert choose_on_calibration(rows, 0.90, 0.01)["cal_cost"] == 1.0
    assert choose_on_calibration(rows, 0.90, 0.0)["cal_cost"] == 3.0


def test_paired_summary_matches_hand_computed_difference():
    from eval.sweep import paired_summary

    run = {f"i{k}": _s("normal", 0.9 if k % 2 else 0.05, "normal", "normal") for k in range(10)}
    imgs = sorted(run)
    idx = np.random.default_rng(7).integers(0, 10, size=(200, 10))
    chosen = {"lo": 0.15, "hi": 0.5}
    out = paired_summary(imgs, [run], chosen, idx)
    # half the images have p=0.9 -> called defective although normal; Sonnet says normal
    assert out["vs_sonnet"]["acc_diff"] == -0.5
    assert out["vs_haiku"]["ci_lo"] <= out["vs_haiku"]["acc_diff"] <= out["vs_haiku"]["ci_hi"]
