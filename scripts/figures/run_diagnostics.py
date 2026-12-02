"""Diagnostic figures for the arm study: is each run overfitting, and is it calibrated?

    python -m scripts.figures.run_diagnostics --arms <arm study analysis dir> --out figures

Reads val_history.csv (validation after every epoch) and per_run.csv (test metrics of the selected
epoch) written by lenrank.arms_study, and writes diagnostics.pdf plus one PNG per page. If the
directory also holds train_loss.csv and lengths.csv (lenrank.arms_study.diagnostics), two more pages
show training against validation loss and the length distribution of every split.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402

from scripts.figures.paper_figures import COLORS, INK, MARKERS, MUTED, STYLES, _legend_above, _style  # noqa: E402

# Pages carry a title line; the colour key sits under it and above the panels.
KEY = {"top": 0.87, "anchor_y": 0.94}
ARMS_LEAD = "training prompts x responses:"

HEADS = [("dist", "64-bin"), ("gaussian", "Gaussian"), ("l1", "L1"), ("tie", "TIE")]
ARMS = [("1x", "40,000 x 1"), ("4x", "10,000 x 4"), ("20x", "2,000 x 20")]
ARM_COLORS = ["#84b9f3", "#257de0", "#0e3d7e"]  # one hue, light to dark: more responses per prompt


def _curve(ax, sub: pd.DataFrame, column: str, color, marker, style, label: str) -> None:
    for _, run in sub.groupby("seed"):
        ax.plot(run["epoch"], run[column], color=color, linewidth=0.8, alpha=0.35)
    mean = sub.groupby("epoch")[column].mean()
    ax.plot(mean.index, mean.to_numpy(), color=color, marker=marker, linestyle=style, linewidth=2, markersize=5,
            label=label)
    best = mean.idxmin()
    ax.scatter([best], [mean.loc[best]], s=110, facecolors="none", edgecolors=INK, linewidths=1.2, zorder=5)


def validation_page(history: pd.DataFrame):
    """Validation CRPS after every epoch. A curve that turns up is overfitting; one still falling is not done."""
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.9))
    for ax, (arm, title) in zip(axes, ARMS):
        for k, (head, label) in enumerate(HEADS):
            sub = history[(history["head"] == head) & (history["arm"] == arm)]
            if len(sub):
                _curve(ax, sub, "val_crps", COLORS[k], MARKERS[k], STYLES[k], label)
        ax.set_title(f"trained on {title}", fontsize=9, color=INK)
        ax.set_ylim(88, 152)
        _style(ax, "epoch", "validation CRPS (tokens, lower is better)")
    fig.suptitle("Is it overfitting? Validation error after each epoch (thin lines: seeds; circle: best epoch)",
                 fontsize=10, color=INK, x=0.01, ha="left")
    _legend_above(fig, axes[2], **KEY)
    return fig


def likelihood_page(history: pd.DataFrame):
    """Validation negative log-likelihood, the loss the two distribution heads are trained on."""
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.9))
    for ax, (head, label) in zip(axes, HEADS[:2]):
        for k, (arm, name) in enumerate(ARMS):
            sub = history[(history["head"] == head) & (history["arm"] == arm)]
            _curve(ax, sub, "val_nll", ARM_COLORS[k], MARKERS[k], STYLES[k], name)
        ax.set_title(f"{label} head", fontsize=9, color=INK)
        _style(ax, "epoch", "validation loss (negative log-likelihood)")
    fig.suptitle("The training loss on held-out data: it rises after 1 to 2 epochs, and fast for the Gaussian head",
                 fontsize=10, color=INK, x=0.01, ha="left")
    _legend_above(fig, axes[0], lead=ARMS_LEAD, **KEY)
    return fig


def calibration_page(per_run: pd.DataFrame):
    """Observed against nominal for four checks on the test set, by training arm."""
    checks = [("coverage_50", 50, "inside the 50% interval"), ("coverage_90", 90, "inside the 90% interval"),
              ("below_q90", 90, "at or below the predicted p90"), ("below_q95", 95, "at or below the predicted p95")]
    order = [a for a, _ in ARMS]
    fig, axes = plt.subplots(1, 4, figsize=(10.5, 3.7))
    for ax, (column, nominal, title) in zip(axes, checks):
        for k, (head, label) in enumerate(HEADS):
            sub = per_run[(per_run["head"] == head) & per_run[column].notna()]
            if sub.empty:
                continue
            mean = 100 * sub.groupby("arm")[column].mean().reindex(order).dropna()
            ax.scatter([order.index(a) for a in sub["arm"]], 100 * sub[column], s=10, color=COLORS[k], alpha=0.45,
                       linewidths=0)
            ax.plot([order.index(a) for a in mean.index], mean.to_numpy(), color=COLORS[k], marker=MARKERS[k],
                    linestyle=STYLES[k], linewidth=2, markersize=5, label=label)
        ax.axhline(nominal, color=INK, linewidth=1, linestyle=(0, (2, 2)))
        ax.annotate("target", (2.2, nominal), xytext=(0, 3), textcoords="offset points", ha="right", fontsize=7, color=INK)
        ax.set_xticks(range(3), ["x 1", "x 4", "x 20"])
        ax.set_xlim(-0.3, 2.3)
        ax.set_title(title, fontsize=9, color=INK)
        _style(ax, "responses per training prompt", "share of test responses (%)")
    fig.suptitle("Is it calibrated? Predicted intervals against what happened on the test set (dots: seeds)",
                 fontsize=10, color=INK, x=0.01, ha="left")
    _legend_above(fig, axes[0], **KEY)
    return fig


def test_page(per_run: pd.DataFrame):
    """Test CRPS, ranking and bias of the predicted mean for every run."""
    order = [a for a, _ in ARMS]
    panels = [("crps", "test CRPS (tokens, lower is better)", 1.0),
              ("kendall_tau_b", "ranking: Kendall tau (higher is better)", 1.0),
              ("bias", "predicted mean minus observed mean (tokens)", 1.0)]
    per_run = per_run.assign(bias=per_run["mean_pred"] - per_run["mean_obs_capped"])
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.7))
    for ax, (column, ylabel, _) in zip(axes, panels):
        for k, (head, label) in enumerate(HEADS):
            sub = per_run[per_run["head"] == head]
            mean = sub.groupby("arm")[column].mean().reindex(order).dropna()
            ax.scatter([order.index(a) for a in sub["arm"]], sub[column], s=10, color=COLORS[k], alpha=0.45, linewidths=0)
            ax.plot([order.index(a) for a in mean.index], mean.to_numpy(), color=COLORS[k], marker=MARKERS[k],
                    linestyle=STYLES[k], linewidth=2, markersize=5, label=label)
        if column == "bias":
            ax.axhline(0, color=INK, linewidth=1, linestyle=(0, (2, 2)))
        ax.set_xticks(range(3), ["40,000 x 1", "10,000 x 4", "2,000 x 20"])
        ax.set_xlim(-0.3, 2.3)
        _style(ax, "training prompts x responses each", ylabel)
    fig.suptitle("Test results of all 30 runs: more prompts beat more responses per prompt (dots: seeds)",
                 fontsize=10, color=INK, x=0.01, ha="left")
    _legend_above(fig, axes[1], **KEY)
    return fig


def loss_page(train_loss: pd.DataFrame, history: pd.DataFrame):
    """Top: training and validation loss of the 64-bin head on one axis. Bottom: training loss of the others."""
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 6.9))
    for ax, (arm, title) in zip(axes[0], ARMS):
        train = train_loss[(train_loss["head"] == "dist") & (train_loss["arm"] == arm)]
        val = history[(history["head"] == "dist") & (history["arm"] == arm)]
        for _, run in train.groupby("seed"):
            ax.plot(run["epoch"], run["train_loss"], color=MUTED, linewidth=0.8, alpha=0.35)
        mean = train.groupby("epoch")["train_loss"].mean()
        ax.plot(mean.index, mean.to_numpy(), color=MUTED, marker="s", linestyle="--", linewidth=2, markersize=5,
                label="training")
        _curve(ax, val, "val_nll", COLORS[0], "o", "-", "validation")
        ax.set_title(f"64-bin head, {title}", fontsize=9, color=INK)
        _style(ax, "epoch", "loss (negative log-likelihood)")
    for ax, (head, label) in zip(axes[1], HEADS[1:]):
        for k, (arm, name) in enumerate(ARMS):
            sub = train_loss[(train_loss["head"] == head) & (train_loss["arm"] == arm)]
            if sub.empty:
                continue
            for _, run in sub.groupby("seed"):
                ax.plot(run["epoch"], run["train_loss"], color=ARM_COLORS[k], linewidth=0.8, alpha=0.35)
            mean = sub.groupby("epoch")["train_loss"].mean()
            ax.plot(mean.index, mean.to_numpy(), color=ARM_COLORS[k], marker=MARKERS[k], linestyle=STYLES[k],
                    linewidth=2, markersize=5, label=name)
        ax.set_title(f"{label} head, training loss", fontsize=9, color=INK)
        _style(ax, "epoch", "training loss (own units)")
    fig.suptitle("Training loss keeps falling while validation loss turns up: the gap is the overfitting",
                 fontsize=10, color=INK, x=0.01, ha="left")
    # Two keys, one per row: the top row's above the page, the bottom row's in the gap between the rows.
    _legend_above(fig, axes[0][0], top=0.975, anchor_y=0.965, lead="top row:", h_pad=4.0)
    handles, labels = axes[1][0].get_legend_handles_labels()
    gap = (axes[0][0].get_position().y0 + axes[1][0].get_position().y1) / 2
    fig.legend([plt.Line2D([], [], linestyle="none"), *handles], [f"bottom row, {ARMS_LEAD}", *labels], loc="center",
               bbox_to_anchor=(0.5, gap - 0.012), ncol=len(labels) + 1, frameon=False, fontsize=8, labelcolor=INK,
               handlelength=2.6, columnspacing=1.4)
    return fig


def lengths_page(lengths: pd.DataFrame):
    """Response-length distribution of each training arm against the test set."""
    series = [("train_1x", "train, 40,000 x 1", ARM_COLORS[0], "-"), ("train_4x", "train, 10,000 x 4", ARM_COLORS[1], "--"),
              ("train_20x", "train, 2,000 x 20", ARM_COLORS[2], "-."), ("test", "test, 1,000 x 20", INK, ":")]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.9))
    for split, label, color, style in series:
        sub = lengths[lengths["split"] == split].sort_values("bin")
        if sub.empty:
            continue
        share = sub["count"].to_numpy() / sub["count"].sum()
        axes[0].step(sub["lower_edge"], 100 * share, where="post", color=color, linestyle=style, linewidth=1.8, label=label)
        axes[1].step(sub["lower_edge"], 100 * share.cumsum(), where="post", color=color, linestyle=style, linewidth=1.8,
                     label=label)
    for ax, ylabel in zip(axes, ("share of responses in the length bin (%)", "responses at or below this length (%)")):
        ax.set_xscale("log")
        ax.set_xticks([1, 10, 100, 1000, 2048], ["1", "10", "100", "1,000", "2,048"])
        ax.minorticks_off()
        _style(ax, "response length (tokens, log scale; last bin = hit the 2,048 cap)", ylabel)
    fig.suptitle("Is the training data like the test data? Response lengths of every training arm against the test set",
                 fontsize=10, color=INK, x=0.01, ha="left")
    _legend_above(fig, axes[1], **KEY)
    return fig


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--arms", required=True)
    parser.add_argument("--out", default="figures")
    args = parser.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    history = pd.read_csv(Path(args.arms) / "val_history.csv")
    per_run = pd.read_csv(Path(args.arms) / "per_run.csv")
    pages = [("test", test_page(per_run)), ("validation", validation_page(history)),
             ("likelihood", likelihood_page(history)), ("calibration", calibration_page(per_run))]
    if (Path(args.arms) / "train_loss.csv").exists():
        pages.insert(2, ("loss", loss_page(pd.read_csv(Path(args.arms) / "train_loss.csv"), history)))
    if (Path(args.arms) / "lengths.csv").exists():
        pages.append(("lengths", lengths_page(pd.read_csv(Path(args.arms) / "lengths.csv"))))
    with PdfPages(out / "diagnostics.pdf") as pdf:
        for name, fig in pages:
            pdf.savefig(fig, bbox_inches="tight")
            fig.savefig(out / f"diagnostics_{name}.png", dpi=170, bbox_inches="tight")
            plt.close(fig)


if __name__ == "__main__":
    main()
