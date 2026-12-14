"""Charts for the threshold sweep (light surface, validated categorical slots 1-3)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SURFACE = "#ffffff"
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"  # series 1-3 of the reference palette
DEEP_AQUA = "#00876c"  # darker aqua for text/outline so the label stays readable


def _style(ax, title: str, subtitle: str) -> None:
    ax.figure.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT_2, labelsize=10)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_xlabel("Cost per 1,000 decisions (USD)", color=TEXT, fontsize=11)
    ax.set_ylabel("Accuracy on 600 held-out images (%)", color=TEXT, fontsize=11)
    ax.figure.text(0.06, 0.96, title, color=TEXT, fontsize=16, fontweight="bold", va="top")
    ax.figure.text(0.06, 0.915, subtitle, color=TEXT_2, fontsize=10.5, va="top",
                   linespacing=1.4)


def _k(v: float) -> float:
    return v * 1000.0  # USD per decision -> USD per 1,000 decisions


def draw_pareto(result: dict, out: Path) -> None:
    rows, refs, chosen = result["rows"], result["refs"], result["chosen"]
    front = [rows[i] for i in result["front"]]
    fig, ax = plt.subplots(figsize=(10, 6.4), dpi=170)
    fig.subplots_adjust(left=0.08, right=0.97, top=0.84, bottom=0.12)
    _style(ax, "Cheap by default, strong only when needed",
           f"Router thresholds (lo x hi grid, {len(rows)} policies) vs. single models. "
           f"Mean of {result['n_runs']} runs; bars are 95% bootstrap intervals.")

    ax.scatter([_k(r["cost"]) for r in rows], [100 * r["acc"] for r in rows], s=46,
               color=BLUE, alpha=0.38, edgecolor=SURFACE, linewidth=1.2, zorder=2,
               label=f"Router policy ({len(rows)} threshold pairs)")
    ax.plot([_k(r["cost"]) for r in front], [100 * r["acc"] for r in front], color=BLUE,
            linewidth=2, marker="o", markersize=7, markeredgecolor=SURFACE, zorder=3,
            label="Pareto frontier")

    for name, label in (("haiku_solo", "Haiku alone"), ("sonnet_solo", "Sonnet alone")):
        r = refs[name]
        ax.errorbar(_k(r["cost"]), 100 * r["acc"],
                    yerr=[[100 * (r["acc"] - r["acc_lo"])], [100 * (r["acc_hi"] - r["acc"])]],
                    fmt="s", color=ORANGE, markersize=9, markeredgecolor=SURFACE, capsize=3,
                    linewidth=1.6, zorder=4,
                    label="Single model (prompt v2)" if name == "haiku_solo" else None)
        left = name == "haiku_solo"
        ax.annotate(label, (_k(r["cost"]), 100 * r["acc"]),
                    xytext=(-14, 0) if left else (-14, 12), textcoords="offset points",
                    ha="right", va="center", color=TEXT, fontsize=10.5, fontweight="bold")
    for name, label in (("sonnet_v1", "Sonnet alone, prompt v1"),
                        ("haiku_v1", "Haiku alone, prompt v1")):
        r = result["v1"].get(name)
        if r:
            ax.scatter([_k(r["cost"])], [100 * r["acc"]], marker="D", s=62, facecolor=SURFACE,
                       edgecolor=ORANGE, linewidth=1.8, zorder=4)
            ax.annotate(label, (_k(r["cost"]), 100 * r["acc"]),
                        xytext=(-12, 0) if name == "sonnet_v1" else (12, 0),
                        textcoords="offset points", ha="right" if name == "sonnet_v1" else "left",
                        va="center", color=TEXT_2, fontsize=9.5)

    ax.errorbar(_k(chosen["cost"]), 100 * chosen["acc"],
                yerr=[[100 * (chosen["acc"] - chosen["acc_lo"])],
                      [100 * (chosen["acc_hi"] - chosen["acc"])]],
                fmt="o", color=AQUA, markersize=13, markeredgecolor=DEEP_AQUA, markeredgewidth=2,
                capsize=3, linewidth=2, zorder=6,
                label=f"Chosen on calibration (lo={chosen['lo']}, hi={chosen['hi']})")
    ax.annotate(f"chosen: {100 * chosen['escalated']:.0f}% escalated",
                (_k(chosen["cost"]), 100 * chosen["acc"]), xytext=(14, -22),
                textcoords="offset points", color=DEEP_AQUA, fontsize=10.5, fontweight="bold")

    ys = [100 * r["acc"] for r in rows] + [100 * refs[n]["acc"] for n in refs]
    ax.set_ylim(min(ys) - 4, max(ys) + 5)
    ax.set_xlim(-0.75, 3.25)
    ax.set_xticks([0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0])
    leg = ax.legend(loc="lower right", frameon=False, fontsize=9.5, labelcolor=TEXT)
    for t in leg.get_texts():
        t.set_color(TEXT)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, facecolor=SURFACE)
    plt.close(fig)


def draw_simple(result: dict, out: Path) -> None:
    """Talk version: vary only `lo` (hi=0.5) against the straight line between models."""
    line = sorted((r for r in result["rows"] if r["hi"] == 0.5), key=lambda r: r["cost"])
    refs = result["refs"]
    fig, ax = plt.subplots(figsize=(10, 6.4), dpi=170)
    fig.subplots_adjust(left=0.08, right=0.97, top=0.84, bottom=0.12)
    _style(ax, "Does routing beat mixing at random?",
           "Dashed line = escalating a random share of pieces; points above it are the router's "
           "gain.\nEach router point is labeled with its lo threshold (hi = 0.5).")
    h, s = refs["haiku_solo"], refs["sonnet_solo"]
    ax.plot([_k(h["cost"]), _k(s["cost"])], [100 * h["acc"], 100 * s["acc"]], color=TEXT_2,
            linewidth=1.6, linestyle=(0, (5, 4)), zorder=1,
            label="Random escalation (straight line)")
    ax.plot([_k(r["cost"]) for r in line], [100 * r["acc"] for r in line], color=BLUE, linewidth=2,
            marker="o", markersize=8, markeredgecolor=SURFACE, zorder=3,
            label="Router, hi = 0.5, varying lo")
    groups: dict[tuple[float, float], list[str]] = {}
    for r in line:
        if r["lo"] == 0.5:
            continue  # identical to Haiku alone
        groups.setdefault((round(_k(r["cost"]), 1), round(100 * r["acc"], 1)), []).append(
            f"{r['lo']:g}")
    for (x, y), names in groups.items():
        near_haiku = x < 0.6
        ax.annotate(" / ".join(sorted(names, reverse=True)), (x, y),
                    xytext=(12, -4) if near_haiku else (0, 11), textcoords="offset points",
                    ha="left" if near_haiku else "center", color=TEXT_2, fontsize=9.5)
    for name, label in (("haiku_solo", "Haiku alone"), ("sonnet_solo", "Sonnet alone")):
        r = refs[name]
        ax.scatter([_k(r["cost"])], [100 * r["acc"]], marker="s", s=90, color=ORANGE,
                   edgecolor=SURFACE, zorder=4,
                   label="Single model" if name == "haiku_solo" else None)
        ax.annotate(label, (_k(r["cost"]), 100 * r["acc"]),
                    xytext=(-14, 0) if name == "haiku_solo" else (0, -20),
                    textcoords="offset points", ha="right" if name == "haiku_solo" else "center",
                    va="center", color=TEXT, fontsize=10.5, fontweight="bold")
    ax.set_xlim(-0.75, 3.25)
    ax.set_xticks([0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0])
    top = max(s["acc"], max(r["acc"] for r in line))
    ax.set_ylim(min(100 * h["acc"], 100 * line[0]["acc"]) - 4, 100 * top + 4)
    leg = ax.legend(loc="lower right", frameon=False, fontsize=9.5)
    for t in leg.get_texts():
        t.set_color(TEXT)
    fig.savefig(out, facecolor=SURFACE)
    plt.close(fig)
