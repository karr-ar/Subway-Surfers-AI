"""Static report charts from benchmark results (matplotlib, Agg backend - no window)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

AGENT_COLOR = {"reactive": "#257de0", "lookahead": "#f47230"}  # fixed per agent family
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


def _label(s):
    return "reactive" if s["agent"] == "reactive" else f"lookahead\nd={s['depth']}"


def _style(ax, title, ylabel):
    ax.set_title(title, loc="left", fontsize=12, color=TEXT, pad=10)
    ax.set_ylabel(ylabel, color=MUTED)
    ax.tick_params(colors=MUTED, length=0)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#bbbbbb")


def _bar(summary, key, ci_key, title, ylabel, path, note):
    fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=150)
    labels = [_label(s) for s in summary]
    vals = [s[key] for s in summary]
    errs = [s.get(ci_key, 0) for s in summary]
    colors = [AGENT_COLOR[s["agent"]] for s in summary]
    bars = ax.bar(labels, vals, color=colors, width=0.6, yerr=errs,
                  error_kw={"ecolor": "#555555", "elinewidth": 1, "capsize": 3})
    for b, v, e in zip(bars, vals, errs):
        ax.text(b.get_x() + b.get_width() / 2, v + e, f"{v:g}", ha="center",
                va="bottom", fontsize=9, color=TEXT)
    _style(ax, title, ylabel)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in AGENT_COLOR.values()]
    ax.legend(handles, AGENT_COLOR.keys(), frameon=False, loc="upper left", fontsize=9)
    fig.text(0.01, 0.01, note, fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path)
    plt.close(fig)


def make_plots(summary, runs, out_dir, source="real"):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    n = summary[0]["episodes"]
    note = f"{n} episodes per agent, same seeds for all. Error bars: 95% CI."
    if source == "mock":
        note += "  MOCK modules - pipeline test only."

    _bar(summary, "mean_distance", "ci95_distance", "Average survival distance",
         "rows survived", out / "survival_distance.png", note)
    _bar(summary, "mean_coins", "ci95_coins", "Average coins collected",
         "coins", out / "coins_collected.png", note)

    # Cost of search vs depth: two separate panels (never a dual axis).
    look = sorted((s for s in summary if s["agent"] == "lookahead"), key=lambda s: s["depth"])
    if look:
        depths = [s["depth"] for s in look]
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), dpi=150)
        series = [("mean_decision_ms", "Decision time per move", "milliseconds"),
                  ("mean_evaluated_states", "States evaluated per move", "states")]
        for ax, (key, title, ylabel) in zip(axes, series):
            ys = [s[key] if s[key] != "" else float("nan") for s in look]
            ax.plot(depths, ys, color=AGENT_COLOR["lookahead"], linewidth=2, marker="o", markersize=6)
            for x, y in zip(depths, ys):
                ax.annotate(f"{y:.3g}", (x, y), textcoords="offset points", xytext=(0, 7),
                            ha="center", fontsize=8, color=TEXT)
            ax.set_xticks(depths)
            ax.set_xlabel("lookahead depth", color=MUTED)
            _style(ax, title, ylabel)
        fig.text(0.01, 0.01, "Lookahead agent only." + ("  MOCK modules." if source == "mock" else ""),
                 fontsize=8, color=MUTED)
        fig.tight_layout(rect=(0, 0.04, 1, 1))
        fig.savefig(out / "search_cost_by_depth.png")
        plt.close(fig)

    # Distribution of survival distance.
    fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=150)
    groups = [[r["distance"] for r in runs if r["agent"] == s["agent"] and r["depth"] == s["depth"]]
              for s in summary]
    bp = ax.boxplot(groups, patch_artist=True, widths=0.55,
                    medianprops={"color": TEXT, "linewidth": 1.5},
                    flierprops={"marker": "o", "markersize": 3, "markerfacecolor": MUTED,
                                "markeredgecolor": "none"})
    for patch, s in zip(bp["boxes"], summary):
        patch.set_facecolor(AGENT_COLOR[s["agent"]])
        patch.set_alpha(0.85)
        patch.set_edgecolor("white")
    ax.set_xticks(range(1, len(summary) + 1), [_label(s) for s in summary])
    _style(ax, "Survival distance per episode", "rows survived")
    fig.text(0.01, 0.01, note.replace(" Error bars: 95% CI.", ""), fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(out / "distance_distribution.png")
    plt.close(fig)
