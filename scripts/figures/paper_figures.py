"""Figures for the final report.

    python -m scripts.figures.paper_figures --arms <arm analysis dir, 160,000 budget> \
        --arms_small <arm analysis dir, 40,000 budget> --sched <sched summary.csv files> --out figures
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

BUDGETS = {"40,000 generations": {"1x": 40_000, "4x": 10_000, "20x": 2_000},
           "160,000 generations": {"1x": 160_000, "4x": 40_000, "20x": 8_000}}
ALSO = {"gittins_lognormal_1x": "Gittins, log-normal head", "gittins_gaussian_1x": "Gittins, Gaussian head"}
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
MARKERS = ["o", "s", "^", "D", "v"]
STYLES = ["-", "--", "-.", ":", (0, (5, 1))]
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e4e4e4"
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
    """Put the legend in one row above the panels."""
    handles, labels = ax.get_legend_handles_labels()
    if lead:
        handles, labels = [plt.Line2D([], [], linestyle="none"), *handles], [lead, *labels]
    rows = 2 if len(labels) > 5 else 1
    fig.tight_layout(rect=(0, 0, 1, top - 0.07 * (rows - 1)), **layout)
    legend = fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, anchor_y), ncol=-(-len(labels) // rows),
                        frameon=False, fontsize=8, labelcolor=INK, handlelength=2.6, columnspacing=1.4)
    if lead:
        legend.legend_handles[0].set_visible(False)
        legend.get_texts()[0].set_position((-18, 0))


def _save(fig, out: Path, name: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(out / f"{name}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def budget_figure(runs: dict[str, pd.DataFrame], out: Path) -> None:
    """Test CRPS and coverage of the 64-bin head against the number of training prompts."""
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.0))
    for k, (budget, prompts) in enumerate(BUDGETS.items()):
        if budget not in runs:
            continue
        sub = runs[budget][runs[budget]["head"] == "dist"]
        for ax, column, scale in zip(axes, ("crps", "coverage_90"), (1, 100)):
            ax.scatter(sub["arm"].map(prompts), sub[column] * scale, s=10, color=COLORS[k], alpha=0.45, linewidths=0)
            mean = (sub.groupby("arm")[column].mean() * scale).reindex(["20x", "4x", "1x"]).dropna()
            xs = [prompts[a] for a in mean.index]
            ax.plot(xs, mean.to_numpy(), color=COLORS[k], marker=MARKERS[k], linestyle=STYLES[k], linewidth=2,
                    markersize=5, label=budget)
            side = (1 if k == 0 else -1) * (1 if column == "crps" else -1)
            for arm, px, py in zip(mean.index, xs, mean.to_numpy()):
                ax.annotate("x" + arm[:-1], (px, py), xytext=(10 * side, 6 if k == 0 else -12),
                            textcoords="offset points", ha="center", fontsize=7, color=MUTED)
    axes[1].axhline(90, color=MUTED, linewidth=1, linestyle=(0, (2, 2)))
    axes[1].annotate("nominal", (160_000, 90), xytext=(0, 3), textcoords="offset points", ha="right", fontsize=7, color=MUTED)
    for ax, ylabel in zip(axes, ("test CRPS (tokens, lower is better)", "coverage of the 90% interval (%)")):
        ax.set_xscale("log")
        ax.set_xticks([2_000, 8_000, 40_000, 160_000], ["2,000", "8,000", "40,000", "160,000"])
        ax.minorticks_off()
        ax.set_xlim(1_100, 230_000)
        ax.margins(y=0.15)
        _style(ax, "distinct training prompts", ylabel)
    _legend_above(fig, axes[0], lead="64-bin head, total budget:")
    _save(fig, out, "budget")


def _line(policy: str) -> dict:
    """Line style of a policy; other predictors under our scheduler are dotted in our color."""
    if policy in SLOT:
        k = SLOT[policy]
        return dict(color=COLORS[k], marker=MARKERS[k], linestyle=STYLES[k], linewidth=2, markersize=5)
    return dict(color=COLORS[0], marker=MARKERS[0], linestyle=":", linewidth=1.6, markersize=5, markerfacecolor="white")


def _cell(summary: pd.DataFrame, n_slots: int, cost: float) -> pd.DataFrame:
    return summary[(summary["n_slots"] == n_slots) & np.isclose(summary["prefill_cost"], cost)]


def latency_figure(summary: pd.DataFrame, out: Path, cost: float, policies: list[tuple[str, str]]) -> None:
    """Mean latency against load, relative to L1 ordering."""
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.0), sharey=False)
    for ax, slots in zip(axes, (1, 8)):
        cell = _cell(summary, slots, cost)
        base = cell[cell["policy"] == "l1"].set_index("rho")["mean_latency"]
        for policy, label in policies:
            mine = cell[cell["policy"] == policy].set_index("rho")["mean_latency"].reindex(base.index)
            ax.plot(100 * base.index, 100 * (mine / base - 1), label=label, **_line(policy))
        ax.axhline(0, color=MUTED, linewidth=1)
        ax.set_title(f"{slots} decode slot{'s' if slots > 1 else ''}", fontsize=9, color=INK)
        _style(ax, "load (%)", "mean latency vs L1 ordering (%)")
    _legend_above(fig, axes[0])
    _save(fig, out, "latency")


def fairness_figure(summary: pd.DataFrame, out: Path, cost: float, rho: float, policies: list[tuple[str, str]]) -> None:
    """Slowdown by length decile, and the worst decile against load."""
    cell = _cell(summary, 1, cost)
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.0))
    for policy, label in policies:
        row = cell[(cell["policy"] == policy) & np.isclose(cell["rho"], rho)]
        axes[0].plot(range(1, 11), row[[f"slow_d{d}" for d in range(10)]].to_numpy().ravel(), label=label,
                     **_line(policy))
        worst = cell[cell["policy"] == policy].sort_values("rho")
        axes[1].plot(100 * worst["rho"], worst["worst_decile_slowdown"], **_line(policy))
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
    parser.add_argument("--arms_small", default=None)
    parser.add_argument("--sched", nargs="*", default=[])
    parser.add_argument("--also", nargs="*", default=[])
    parser.add_argument("--out", default="figures")
    parser.add_argument("--cost", type=float, default=0.015)
    parser.add_argument("--rho", type=float, default=0.9)
    args = parser.parse_args(argv)
    out = Path(args.out)
    dirs = {"40,000 generations": args.arms_small, "160,000 generations": args.arms}
    runs = {budget: pd.read_csv(Path(d) / "per_run.csv") for budget, d in dirs.items() if d}
    if runs:
        budget_figure(runs, out)
    if args.sched:
        summary = pd.concat([pd.read_csv(f) for f in args.sched], ignore_index=True)
        summary = summary.drop_duplicates(["rho", "n_slots", "prefill_cost", "policy"])
        names = {"gittins": "Gittins, 64-bin (ours)", "l1_preempt": "preemptive L1", "tie": "TIE", "ltr": "LTR",
                 "l1": "L1 ordering"}
        have = set(summary["policy"])
        also = [(p, ALSO.get(p, "Gittins, " + p[len("gittins_"):].replace("_", " "))) for p in args.also if p in have]
        latency_figure(summary, out, args.cost,
                       [(p, names[p]) for p in ("gittins", "l1_preempt", "tie", "ltr") if p in have] + also)
        fairness_figure(summary, out, args.cost, args.rho,
                        [(p, names[p]) for p in ("gittins", "l1_preempt", "ltr", "l1") if p in have] + also)

if __name__ == "__main__":
    main()
