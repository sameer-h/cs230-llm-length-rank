"""Figures for the final report, drawn from the analysis tables.

    python -m scripts.figures.paper_figures --arms <arm study analysis dir> --sched <sched summary.csv> --out figures

--arms needs per_run.csv from lenrank.arms_study; --sched needs summary.csv from
lenrank.sched_study (the columns used are listed in SCHED_COLUMNS). Either may be omitted.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

# Colour-blind-safe series colours, always assigned in this order; markers and line styles repeat the
# identity so that nothing depends on colour alone.
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
MARKERS = ["o", "s", "^", "D", "v"]
STYLES = ["-", "--", "-.", ":", (0, (5, 1))]
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e4e4e4"
# A scheduler keeps its colour and marker in every figure.
SLOT = {"gittins": 0, "l1_preempt": 1, "tie": 2, "ltr": 3, "l1": 4}
SCHED_COLUMNS = ["rho", "n_slots", "prefill_cost", "policy", "mean_latency", "worst_decile_slowdown"] + [
    f"slow_d{d}" for d in range(10)]


def _style(ax, xlabel: str, ylabel: str) -> None:
    ax.set_xlabel(xlabel, color=INK)
    ax.set_ylabel(ylabel, color=INK)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=8)


def _legend_above(fig, ax, top: float = 0.93, lead: str | None = None, anchor_y: float = 1.0, **layout) -> None:
    """The colour key as one row above the panels, so it never covers a curve. Call it last, instead of ax.legend.

    The key lists the labelled artists of `ax`; `lead` is a short caption written before the first entry. `top` is
    the share of the figure height left to the panels and `anchor_y` the top edge of the key.
    """
    handles, labels = ax.get_legend_handles_labels()
    if lead:
        handles, labels = [plt.Line2D([], [], linestyle="none"), *handles], [lead, *labels]
    fig.tight_layout(rect=(0, 0, 1, top), **layout)
    legend = fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, anchor_y), ncol=len(labels),
                        frameon=False, fontsize=8, labelcolor=INK, handlelength=2.6, columnspacing=1.4)
    if lead:  # the caption has no key in front of it
        legend.legend_handles[0].set_visible(False)
        legend.get_texts()[0].set_position((-18, 0))


def _save(fig, out: Path, name: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(out / f"{name}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def budget_figure(per_run: pd.DataFrame, out: Path) -> None:
    """Test CRPS and 90% interval coverage against responses per training prompt, one line per head."""
    heads = [("dist", "64-bin"), ("gaussian", "Gaussian"), ("l1", "L1"), ("tie", "TIE")]
    arms = ["1x", "4x", "20x"]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.0))
    for k, (head, label) in enumerate(heads):
        sub = per_run[per_run["head"] == head]
        for ax, column in zip(axes, ("crps", "coverage_90")):
            if column not in sub.columns or sub[column].isna().all():
                continue
            x = [arms.index(a) for a in sub["arm"]]
            ax.scatter(x, sub[column] * (100 if column == "coverage_90" else 1), s=10, color=COLORS[k], alpha=0.45,
                       linewidths=0)
            mean = sub.groupby("arm")[column].mean().reindex(arms).dropna() * (100 if column == "coverage_90" else 1)
            xs = [arms.index(a) for a in mean.index]
            ax.plot(xs, mean.to_numpy(), color=COLORS[k], marker=MARKERS[k], linestyle=STYLES[k], linewidth=2,
                    markersize=5, label=label)
    axes[1].axhline(90, color=MUTED, linewidth=1, linestyle=(0, (2, 2)))
    axes[1].annotate("nominal", (2, 90), xytext=(0, 3), textcoords="offset points", ha="right", fontsize=7, color=MUTED)
    for ax, ylabel in zip(axes, ("test CRPS (tokens, lower is better)", "coverage of the 90% interval (%)")):
        ax.set_xticks(range(3), ["40,000 x 1", "10,000 x 4", "2,000 x 20"])
        ax.set_xlim(-0.25, 2.25)
        _style(ax, "training prompts x responses each", ylabel)
    _legend_above(fig, axes[0])
    _save(fig, out, "budget")


def _cell(summary: pd.DataFrame, n_slots: int, cost: float) -> pd.DataFrame:
    return summary[(summary["n_slots"] == n_slots) & np.isclose(summary["prefill_cost"], cost)]


def latency_figure(summary: pd.DataFrame, out: Path, cost: float, policies: list[tuple[str, str]]) -> None:
    """Mean latency relative to L1 ordering against load, for one and eight slots."""
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.0), sharey=False)
    for ax, slots in zip(axes, (1, 8)):
        cell = _cell(summary, slots, cost)
        base = cell[cell["policy"] == "l1"].set_index("rho")["mean_latency"]
        for policy, label in policies:
            k = SLOT[policy]
            mine = cell[cell["policy"] == policy].set_index("rho")["mean_latency"].reindex(base.index)
            ax.plot(100 * base.index, 100 * (mine / base - 1), color=COLORS[k], marker=MARKERS[k], linestyle=STYLES[k],
                    linewidth=2, markersize=5, label=label)
        ax.axhline(0, color=MUTED, linewidth=1)
        ax.set_title(f"{slots} decode slot{'s' if slots > 1 else ''}", fontsize=9, color=INK)
        _style(ax, "load (%)", "mean latency vs L1 ordering (%)")
    _legend_above(fig, axes[0])
    _save(fig, out, "latency")


def fairness_figure(summary: pd.DataFrame, out: Path, cost: float, rho: float, policies: list[tuple[str, str]]) -> None:
    """Left: slowdown by length decile at one load. Right: the worst decile against load, with the line."""
    cell = _cell(summary, 1, cost)
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.0))
    for policy, label in policies:
        k = SLOT[policy]
        row = cell[(cell["policy"] == policy) & np.isclose(cell["rho"], rho)]
        axes[0].plot(range(1, 11), row[[f"slow_d{d}" for d in range(10)]].to_numpy().ravel(), color=COLORS[k],
                     marker=MARKERS[k], linestyle=STYLES[k], linewidth=2, markersize=5, label=label)
        worst = cell[cell["policy"] == policy].sort_values("rho")
        axes[1].plot(100 * worst["rho"], worst["worst_decile_slowdown"], color=COLORS[k], marker=MARKERS[k],
                     linestyle=STYLES[k], linewidth=2, markersize=5)
    line = dict(color=INK, linewidth=1, linestyle=(0, (2, 2)))
    axes[0].axhline(1 / (1 - rho), label="fairness line", **line)
    loads = np.sort(cell["rho"].unique())
    axes[1].plot(100 * loads, 1 / (1 - loads), **line)
    for ax in axes:
        ax.set_yscale("log")
        ax.set_yticks([2, 5, 10, 20, 40], ["2", "5", "10", "20", "40"])
        ax.minorticks_off()
    axes[0].set_xticks(range(1, 11))
    _style(axes[0], f"length decile (1 = shortest), load {100 * rho:.0f}%", "mean slowdown")
    _style(axes[1], "load (%)", "slowdown of the worst decile")
    _legend_above(fig, axes[0])
    _save(fig, out, "fairness")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--arms", default=None)
    parser.add_argument("--sched", default=None)
    parser.add_argument("--out", default="figures")
    parser.add_argument("--cost", type=float, default=0.01)
    parser.add_argument("--rho", type=float, default=0.9)
    args = parser.parse_args(argv)
    out = Path(args.out)
    if args.arms:
        budget_figure(pd.read_csv(Path(args.arms) / "per_run.csv"), out)
    if args.sched:
        summary = pd.read_csv(args.sched)
        names = {"gittins": "Gittins, 64-bin (ours)", "l1_preempt": "preemptive L1", "tie": "TIE", "ltr": "LTR",
                 "l1": "L1 ordering"}
        have = set(summary["policy"])
        latency_figure(summary, out, args.cost, [(p, names[p]) for p in ("gittins", "l1_preempt", "tie", "ltr") if p in have])
        fairness_figure(summary, out, args.cost, args.rho,
                        [(p, names[p]) for p in ("gittins", "l1_preempt", "ltr", "l1") if p in have])


if __name__ == "__main__":
    main()
