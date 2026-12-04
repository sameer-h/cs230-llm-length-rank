"""Reproducible, matched-prompt histograms and box plots of the training arms."""
from __future__ import annotations

import argparse
import json
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd

ARMS = {"1x": 1, "4x": 4, "20x": 20}
COLUMNS = ["prompt_hash", "prompt", "sample_idx", "resp_len", "censored"]


def sample_prompts(
    arms_dir: str | Path, seed: int = 0, resample_panel: int | None = None,
) -> tuple[list[str], dict[str, pd.DataFrame]]:
    """Sample nine unique 20x training prompts, checking nesting rather than assuming it."""
    if resample_panel is not None and resample_panel not in range(1, 10):
        raise ValueError("resample_panel must be between 1 and 9")
    frames = {}
    for arm, k in ARMS.items():
        path = Path(arms_dir) / f"arm_{arm}" / "train.parquet"
        df = pd.read_parquet(path, columns=COLUMNS)
        if df[COLUMNS].isna().any().any() or df.duplicated(["prompt_hash", "sample_idx"]).any():
            raise ValueError(f"{path}: missing values or duplicate responses")
        lengths = df["resp_len"].to_numpy(dtype=float)
        if not (np.isfinite(lengths) & (lengths >= 0) & (lengths == np.floor(lengths))).all():
            raise ValueError(f"{path}: response lengths must be finite nonnegative integers")
        groups = df.groupby("prompt_hash")
        if (groups.size().ne(k).any() or not df["sample_idx"].isin(range(k)).all()
                or groups["prompt"].nunique().ne(1).any()):
            raise ValueError(f"{path}: expected one prompt text and samples 0..{k - 1} per prompt")
        frames[arm] = df

    pool = sorted(frames["20x"]["prompt_hash"].unique())
    if len(pool) < 9:
        raise ValueError("the 20x training arm must contain at least nine unique prompts")
    for arm in ("1x", "4x"):
        if not set(pool) <= set(frames[arm]["prompt_hash"]):
            raise ValueError(f"20x prompts are not a subset of the {arm} training arm")
    rng = np.random.default_rng(seed)
    selected = rng.choice(pool, size=9, replace=False).tolist()
    if resample_panel is not None:
        candidates = sorted(set(pool) - set(selected))
        if not candidates:
            raise ValueError("resampling requires at least ten unique 20x prompts")
        selected[resample_panel - 1] = str(rng.choice(candidates))
    frames = {arm: df[df["prompt_hash"].isin(selected)].sort_values(["prompt_hash", "sample_idx"])
              for arm, df in frames.items()}
    reference = frames["20x"].set_index(["prompt_hash", "sample_idx"])
    for arm in ("1x", "4x"):
        actual = frames[arm].set_index(["prompt_hash", "sample_idx"])
        if not actual.equals(reference.loc[actual.index, actual.columns]):
            raise ValueError(f"{arm}: sampled responses or prompt text differ from the nested 20x data")
    return selected, frames


def histogram_edges(lengths: np.ndarray, bin_width: int) -> np.ndarray:
    """Zero-based integer-width buckets covering all plotted responses."""
    if bin_width < 1:
        raise ValueError("bin_width must be a positive integer")
    high = (int(np.max(lengths)) // bin_width + 1) * bin_width
    return np.arange(0, high + bin_width, bin_width, dtype=np.int64)


def plot_lengths(
    arms_dir: str | Path, out_dir: str | Path, seed: int = 0, bin_width: int = 64,
    resample_panel: int | None = None,
) -> dict:
    import matplotlib as mpl
    from matplotlib.backends.backend_pdf import PdfPages
    from matplotlib.figure import Figure
    from matplotlib.ticker import MaxNLocator

    if bin_width < 1:
        raise ValueError("bin_width must be a positive integer")
    selected, frames = sample_prompts(arms_dir, seed, resample_panel=resample_panel)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    reference = frames["20x"].set_index("prompt_hash")
    prompts = [str(reference.loc[h, "prompt"].iloc[0]) for h in selected]
    edges = histogram_edges(frames["20x"]["resp_len"].to_numpy(), bin_width)
    manifest = {
        "arms_dir": str(Path(arms_dir).resolve()), "split": "train", "seed": seed,
        "bin_width": bin_width, "resample_panel": resample_panel,
        "note": "Nested arms reuse responses; cap-hit lengths are observed, not latent lengths.",
        "prompts": [{"panel": i, "prompt_hash": h, "prompt": prompt, "bin_edges": edges.tolist()}
                    for i, (h, prompt) in enumerate(zip(selected, prompts), 1)],
        "figures": [],
    }
    pd.concat([df.assign(arm=arm) for arm, df in frames.items()], ignore_index=True).to_csv(
        out / "sampled_responses.csv", index=False)
    colors = {"1x": "#52514e", "4x": "#2a78d6", "20x": "#eb6834"}
    style = {"font.size": 10, "axes.titlesize": 10, "pdf.fonttype": 42, "text.parse_math": False}
    with mpl.rc_context(style), PdfPages(out / "response_lengths.pdf") as report:
        for arm, df in frames.items():
            groups = [df[df["prompt_hash"] == h] for h in selected]
            max_count = max(int(np.histogram(g["resp_len"], bins=edges)[0].max()) for g in groups)
            for kind in ("histogram", "boxplot"):
                fig = Figure(figsize=(18, 11))
                axes = fig.subplots(3, 3).flat
                fig.subplots_adjust(left=0.06, right=0.98, bottom=0.12, top=0.91, wspace=0.24, hspace=0.48)
                fig.suptitle(f"{arm} training arm: response-length {kind}s", fontsize=18, y=0.98)
                for i, (ax, group) in enumerate(zip(axes, groups), 1):
                    lengths = group["resp_len"].to_numpy()
                    censored = group["censored"].to_numpy(dtype=bool)
                    ax.set_title(f"Prompt {i}", loc="left", pad=10)
                    ax.text(0.98, 0.96, f"n={len(lengths)} | capped={int(censored.sum())}",
                            transform=ax.transAxes, ha="right", va="top", fontsize=9,
                            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85, "pad": 2})
                    if kind == "histogram":
                        ax.hist(lengths, bins=edges, color=colors[arm], edgecolor="white", linewidth=0.7)
                        ax.set_ylim(0, max_count + 1)
                        ax.yaxis.set_major_locator(MaxNLocator(integer=True))
                        ax.set_ylabel("Responses")
                    else:
                        ax.boxplot([lengths], vert=False, widths=0.35, showfliers=False,
                                   patch_artist=True, boxprops={"facecolor": colors[arm], "alpha": 0.3},
                                   medianprops={"color": "#0b0b0b"})
                        y = np.linspace(0.94, 1.06, len(lengths)) if len(lengths) > 1 else np.ones(1)
                        ax.scatter(lengths[~censored], y[~censored], s=24, color=colors[arm], zorder=3)
                        ax.scatter(lengths[censored], y[censored], s=36, color="#b42318",
                                   marker="x", zorder=4)
                        ax.set_ylim(0.65, 1.35)
                        ax.set_yticks([])
                    ax.set_xlim(edges[0], edges[-1])
                    ax.set_xlabel("Response length (Qwen tokens)")
                    ax.grid(axis="x", color="#e6e5e1", linewidth=0.6)
                    ax.set_axisbelow(True)
                    for side in ("top", "right"):
                        ax.spines[side].set_visible(False)
                description = (f"Counts per {bin_width}-token bucket; identical bucket edges and x ranges "
                               "across all prompts and arms." if kind == "histogram" else
                               "Box: median and IQR; whiskers: 1.5 IQR. Dots: individual responses; red x: capped.")
                fig.text(0.06, 0.025, description + "\n"
                         "The 1x arm has one observation per prompt, so it cannot estimate within-prompt spread. "
                         "Capped lengths are lower bounds.\n"
                         "Full prompt text is on the reference pages in the combined PDF "
                         "and is saved in sampled_prompts.json.", fontsize=10)
                base = f"{arm}_{kind}"
                for ext in ("png", "pdf"):
                    fig.savefig(out / f"{base}.{ext}", dpi=160)
                report.savefig(fig)
                manifest["figures"].append(base)
        # Keep full prompts in the self-contained report without shrinking the plot panels.
        lines = []
        for i, (h, prompt) in enumerate(zip(selected, prompts), 1):
            lines.extend([f"Prompt {i} | {h}", ""])
            for line in prompt.splitlines():
                lines.extend(textwrap.wrap(line, width=110, expand_tabs=True) or [""])
            lines.extend(["", ""])
        for start in range(0, len(lines), 65):
            fig = Figure(figsize=(12, 14))
            fig.text(0.06, 0.97, "Full sampled prompt text", fontsize=16, va="top")
            fig.text(0.06, 0.93, "\n".join(lines[start:start + 65]), fontsize=9,
                     family="monospace", va="top", linespacing=1.35)
            report.savefig(fig)
    (out / "sampled_prompts.json").write_text(json.dumps(manifest, indent=2))
    print(f"[plot_lengths] wrote six 3x3 figures and response_lengths.pdf to {out}")
    return manifest


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arms_dir", default="data/qwen")
    parser.add_argument("--out_dir", default="results/response_lengths")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--bin_width", type=int, default=64, help="tokens per histogram bucket (1 = unbucketed)")
    parser.add_argument("--resample_panel", type=int, choices=range(1, 10),
                        help="replace one panel from the seed's original nine with a new random prompt")
    args = parser.parse_args(argv)
    return plot_lengths(args.arms_dir, args.out_dir, seed=args.seed, bin_width=args.bin_width,
                        resample_panel=args.resample_panel)


if __name__ == "__main__":
    main()
