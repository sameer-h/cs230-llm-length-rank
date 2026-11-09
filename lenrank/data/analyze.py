"""Descriptive analysis of the processed LMSYS-Chat-1M response-length data.

Inputs are the files written by `lenrank.data.prepare` (train/val/test splits,
duplicates.parquet, prep_stats.json); the dataset is LMSYS-Chat-1M (Zheng et al., ICLR 2024).
Outputs, all small:

* per_model_summary.csv   length statistics per answering model, cap (censoring) diagnostics,
                          Spearman correlation between prompt and reply length.
* length_hist.{pdf,png}   reply-length distributions (log x-axis) for the top_k models.
* noise_ceiling.{json,csv} agreement between two replies of the same model to the same prompt.
* cross_model_corr.csv    agreement of reply lengths across models on shared prompts.
* data_summary.json       split totals plus the filter funnel from prep_stats.json.

Two analyses test modeling assumptions:

Noise ceiling. A prompt-only predictor cannot beat the randomness of sampling: the same
prompt sent twice to the same model yields replies of different lengths. For every
(prompt_hash, model) group with >= 2 replies we draw ONE random pair (seeded), so pairs are
independent across groups, and measure how well reply A ranks reply B (Kendall tau-b,
Spearman, weighted pairwise accuracy). We also estimate the intraclass correlation ICC(1)
of log(1 + length) (Shrout and Fleiss, 1979) from the same pairs. Under a Gaussian
random-effects model, log L = mu(prompt, model) + noise, the best possible predictor mu
reaches Pearson correlation sqrt(ICC) with a fresh reply, i.e. Kendall tau
(2 / pi) * arcsin(sqrt(ICC)) (Greiner's relation for bivariate normals; Kendall, 1948).
Confidence intervals are percentile bootstraps over groups with a fresh pair per group in
every replicate. Repeated prompts skew short and generic, so the median prompt length of
the groups is reported next to the model-wide median.

Cap detection. Many serving setups cap max-new-tokens; capped replies pile up at one length
and their labels are censored. Besides the share of rows at the modal / maximal length we
flag a cap when one log-length bin in the upper half of a model's distribution holds far
more rows than bins a little further away on both sides (see `detect_cap`). The bin test also
catches caps that are smeared over a few lengths because the label tokenizer differs from
the model's own tokenizer.

CLI:
    python -m lenrank.data.analyze --data_dir data/processed --out_dir results/analysis --top_k 6
"""
from __future__ import annotations

import argparse
import importlib
import itertools
import json
import warnings
import zlib
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

SPLITS = ("train", "val", "test")
POOLED = "pooled"

# Cap detector settings (see `detect_cap`).
CAP_MIN_ROWS = 100
CAP_BIN_WIDTH = 0.1  # width of a bin in ln(resp_len), about 10% in length
CAP_NEIGHBOR_OFFSETS = (2, 3, 4)  # bins on each side that form the local baseline
CAP_MIN_RATIO = 3.0  # peak count / (baseline + 1) needed to flag a cap
CAP_MIN_SHARE = 0.02  # peak bin must hold at least this share of the model's rows ...
CAP_MIN_COUNT = 20  # ... and at least this many rows

# Figure style: small multiples sized for ~0.45 of a LaTeX text width.
INK = "#0b0b0b"
INK_MUTED = "#52514e"
SERIES = "#2a78d6"
FIG_WIDTH_IN = 3.1
_RC = {
    "font.family": "sans-serif",
    "font.size": 8,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7,
    "axes.linewidth": 0.6,
    "axes.edgecolor": INK_MUTED,
    "axes.labelcolor": INK,
    "text.color": INK,
    "xtick.color": INK_MUTED,
    "xtick.major.width": 0.6,
    "xtick.minor.width": 0.4,
    "xtick.major.size": 3.0,
    "xtick.minor.size": 1.5,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
}


# ----------------------------------------------------------------------------- metrics


def _kendall_tau_b(lengths: np.ndarray, scores: np.ndarray) -> float:
    from scipy.stats import kendalltau

    return float(kendalltau(lengths, scores, variant="b").statistic)


def _spearman(lengths: np.ndarray, scores: np.ndarray) -> float:
    from scipy.stats import spearmanr

    return float(spearmanr(lengths, scores).statistic)


def _weighted_pairwise_accuracy(lengths: np.ndarray, scores: np.ndarray) -> float:
    """Pairwise ordering accuracy weighted by |L_i - L_j|; tied scores count 0.5. O(n log n).

    Let C, D, T be the total weight of concordant, discordant and score-tied pairs and
    W = C + D + T = sum_{i<j} |L_i - L_j|. The accuracy is (C + T / 2) / W = 1/2 + (C - D) / (2 W).
    Because sign(s_i - s_j) * |L_i - L_j| * sign(L_i - L_j) = sign(s_i - s_j) * (L_i - L_j),
    C - D = sum_i L_i * (#{j: s_j < s_i} - #{j: s_j > s_i}), which needs only score ranks.
    W follows from the sorted lengths: sum_k L_(k) * (2k - n + 1) with 0-based k.
    """
    L = np.asarray(lengths, dtype=np.float64)
    s = np.asarray(scores, dtype=np.float64)
    n = L.size
    s_sorted = np.sort(s)
    below = np.searchsorted(s_sorted, s, side="left")
    above = n - np.searchsorted(s_sorted, s, side="right")
    c_minus_d = float(np.dot(L, below - above))
    w = float(np.dot(np.sort(L), 2.0 * np.arange(n) - n + 1.0))
    return 0.5 + 0.5 * c_minus_d / w if w > 0 else float("nan")


def _metric_functions() -> tuple[dict[str, Callable], str]:
    """Use lenrank.metrics when it is importable, otherwise the private fallbacks above."""
    try:
        m = importlib.import_module("lenrank.metrics")
        fns = {
            "kendall_tau_b": m.kendall_tau_b,
            "spearman": m.spearman,
            "weighted_pairwise_accuracy": m.weighted_pairwise_accuracy,
        }
        return fns, "lenrank.metrics"
    except Exception:  # missing or incomplete module
        fns = {
            "kendall_tau_b": _kendall_tau_b,
            "spearman": _spearman,
            "weighted_pairwise_accuracy": _weighted_pairwise_accuracy,
        }
        return fns, "fallback (scipy + private O(n log n) weighted accuracy)"


def _defined(x: np.ndarray, y: np.ndarray) -> bool:
    """Rank correlations need >= 3 points and variation in both arrays."""
    return x.size >= 3 and np.ptp(x) > 0 and np.ptp(y) > 0


def _rank_corr(fn: Callable, x: np.ndarray, y: np.ndarray) -> float:
    if not _defined(x, y):
        return float("nan")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return float(fn(x, y))


# ----------------------------------------------------------------------------- loading


def load_processed(data_dir: str | Path, columns: tuple[str, ...] = ("model", "prompt_hash", "prompt_len", "resp_len")) -> pd.DataFrame:
    """Concatenate the processed splits (without prompt text) and add a `split` column."""
    frames = []
    for name in SPLITS:
        path = Path(data_dir) / f"{name}.parquet"
        if path.exists():
            frames.append(pd.read_parquet(path, columns=list(columns)).assign(split=name))
    if not frames:
        raise FileNotFoundError(f"no processed splits found in {data_dir}")
    df = pd.concat(frames, ignore_index=True)
    df["split"] = pd.Categorical(df["split"], categories=list(SPLITS))
    return df


# ----------------------------------------------------------------------------- per-model summary


def detect_cap(lengths: np.ndarray) -> dict:
    """Flag a max-length cap: a narrow pile-up of replies in the upper half of the distribution.

    Lengths are binned in ln(length) with width CAP_BIN_WIDTH. For each bin above the median
    the baseline is the mean count of the bins CAP_NEIGHBOR_OFFSETS away on both sides (bins
    beyond the maximum count as 0, which is exactly what censoring produces). A cap is flagged
    when the best bin holds >= max(CAP_MIN_COUNT, CAP_MIN_SHARE * n) rows and
    count / (baseline + 1) >= CAP_MIN_RATIO. A smooth (e.g. log-normal) tail gives ratios
    near 1. Returns cap_suspect, cap_len_est (most frequent length in the peak bin),
    cap_peak_ratio, and cap_excess_share = (count - baseline) / n, an estimate of the share of
    replies piled up by the cap.
    """
    out = {"cap_suspect": False, "cap_len_est": np.nan, "cap_peak_ratio": np.nan, "cap_excess_share": np.nan}
    L = np.asarray(lengths, dtype=np.int64)
    n = L.size
    if n < CAP_MIN_ROWS:
        return out
    x = np.log(np.maximum(L, 1))
    b = np.floor(x / CAP_BIN_WIDTH).astype(np.int64)
    pad = max(CAP_NEIGHBOR_OFFSETS)
    b0 = b.min() - pad
    counts = np.bincount(b - b0, minlength=int(b.max() - b0) + pad + 1).astype(np.float64)
    idx = np.arange(pad, counts.size - pad)
    neighbors = np.stack([counts[idx - k] for k in CAP_NEIGHBOR_OFFSETS] + [counts[idx + k] for k in CAP_NEIGHBOR_OFFSETS])
    baseline = neighbors.mean(axis=0)
    ratio = counts[idx] / (baseline + 1.0)
    eligible = ((idx + b0) * CAP_BIN_WIDTH >= np.median(x)) & (counts[idx] >= max(CAP_MIN_COUNT, CAP_MIN_SHARE * n))
    if not eligible.any():
        return out
    j = int(np.argmax(np.where(eligible, ratio, -np.inf)))
    out["cap_peak_ratio"] = float(ratio[j])
    if ratio[j] >= CAP_MIN_RATIO:
        vals, cnt = np.unique(L[b == idx[j] + b0], return_counts=True)
        out.update(
            cap_suspect=True,
            cap_len_est=int(vals[np.argmax(cnt)]),
            cap_excess_share=float((counts[idx[j]] - baseline[j]) / n),
        )
    return out


def summarize_models(df: pd.DataFrame, spearman_fn: Callable | None = None) -> pd.DataFrame:
    """One row per model: split counts, length quantiles, cap diagnostics, Spearman(prompt_len, resp_len)."""
    spearman_fn = spearman_fn or _spearman
    split_counts = pd.crosstab(df["model"], df["split"]).reindex(columns=list(SPLITS), fill_value=0)
    rows = []
    for model, g in df.groupby("model", sort=False, observed=True):
        L = g["resp_len"].to_numpy(dtype=np.int64)
        P = g["prompt_len"].to_numpy(dtype=np.int64)
        vals, cnt = np.unique(L, return_counts=True)
        k = int(np.argmax(cnt))
        modal_share = float(cnt[k] / L.size)
        rows.append(
            {
                "model": model,
                **{f"n_{s}": int(split_counts.loc[model, s]) for s in SPLITS},
                "n_total": int(L.size),
                "resp_len_mean": float(L.mean()),
                "resp_len_median": float(np.median(L)),
                "resp_len_p90": float(np.percentile(L, 90)),
                "resp_len_p99": float(np.percentile(L, 99)),
                "resp_len_max": int(L.max()),
                "share_ge_98pct_max": float(np.mean(L >= 0.98 * L.max())),
                "modal_len": int(vals[k]) if modal_share > 0.01 else np.nan,
                "modal_share": modal_share,
                **detect_cap(L),
                "prompt_len_median": float(np.median(P)),
                "spearman_prompt_resp": _rank_corr(spearman_fn, P.astype(float), L.astype(float)),
            }
        )
    out = pd.DataFrame(rows).sort_values(["n_total", "model"], ascending=[False, True]).reset_index(drop=True)
    for col in ("modal_len", "cap_len_est"):
        out[col] = out[col].astype("Int64")
    return out


# ----------------------------------------------------------------------------- figure


def _log_axis(ax) -> None:
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

    ax.set_xscale("log")
    ax.xaxis.set_major_locator(LogLocator(base=10))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.xaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10)))
    ax.xaxis.set_minor_formatter(NullFormatter())


def plot_length_hist(df: pd.DataFrame, models: list[str], summary: pd.DataFrame, out_base: str | Path) -> list[Path]:
    """Small multiples of reply-length densities on a shared log x-axis; saves .pdf and .png.

    Bins are integer-aligned and log-spaced; heights are the share of a model's replies per
    unit of log10 length, each panel on its own y-scale. The dashed line marks the median.
    A detected cap is noted next to the row count. No title: the caption describes the figure.
    """
    import matplotlib as mpl
    from matplotlib.figure import Figure

    out_base = Path(out_base)
    caps = summary.set_index("model")["cap_len_est"] if len(summary) else pd.Series(dtype="Int64")
    sub = df[df["model"].isin(models)]
    lmax = max(int(sub["resp_len"].max()) if len(sub) else 2, 2)
    edges = np.unique(np.rint(np.geomspace(1, lmax + 1, 56))) - 0.5
    log_width = np.diff(np.log10(edges))
    paths = []
    with mpl.rc_context(_RC):
        k = max(len(models), 1)
        fig = Figure(figsize=(FIG_WIDTH_IN, 0.45 * k + 0.5))
        axes = fig.subplots(k, 1, sharex=True, squeeze=False)[:, 0]
        for ax, model in zip(axes, models):
            L = sub.loc[sub["model"] == model, "resp_len"].to_numpy()
            dens = np.histogram(L, bins=edges)[0] / max(L.size, 1) / log_width
            ax.stairs(dens, edges, fill=True, color=SERIES, alpha=0.22, linewidth=0)
            ax.stairs(dens, edges, color=SERIES, linewidth=0.8)
            if L.size:
                ax.axvline(np.median(L), color=INK_MUTED, linewidth=0.6, linestyle=(0, (2, 2)))
            ax.set_ylim(0, max(dens.max(), 1e-12) * 1.6)  # headroom keeps labels clear of the bars
            ax.set_yticks([])
            for side in ("left", "right", "top"):
                ax.spines[side].set_visible(False)
            ax.text(0.01, 0.95, model, transform=ax.transAxes, ha="left", va="top", fontsize=7.5, color=INK)
            note = f"n={L.size:,}"
            cap = caps.get(model, pd.NA)
            if pd.notna(cap):
                note += f", cap ≈ {int(cap)}"
            ax.text(0.99, 0.95, note, transform=ax.transAxes, ha="right", va="top", fontsize=7, color=INK_MUTED)
            ax.tick_params(axis="x", which="both", bottom=True, labelbottom=False)
        _log_axis(axes[-1])
        axes[-1].set_xlim(edges[0], edges[-1])
        axes[-1].tick_params(axis="x", labelbottom=True)
        axes[-1].set_xlabel("response length (tokens)")
        fig.supylabel("share of replies (density)", fontsize=8.5, x=0.02)
        fig.subplots_adjust(hspace=0.12, left=0.08, right=0.98, top=0.98, bottom=0.5 / (0.45 * k + 0.5))
        for ext in ("pdf", "png"):
            path = out_base.with_suffix(f".{ext}")
            fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.02)
            paths.append(path)
    return paths


# ----------------------------------------------------------------------------- noise ceiling


def draw_pairs(
    order: np.ndarray, starts: np.ndarray, sizes: np.ndarray, groups: np.ndarray, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Draw one random ordered pair of distinct rows from each group in `groups`.

    Rows of group g are order[starts[g] : starts[g] + sizes[g]] (sizes >= 2). Every ordered
    pair of distinct rows is equally likely, so which reply plays "A" is random. Returns
    the row indices (a, b).
    """
    s = sizes[groups]
    st = starts[groups]
    i = np.floor(rng.random(groups.size) * s).astype(np.int64)
    j = np.floor(rng.random(groups.size) * (s - 1)).astype(np.int64)
    j += j >= i
    return order[st + i], order[st + j]


def icc_from_pairs(x: np.ndarray, y: np.ndarray) -> float:
    """One-way random-effects ICC(1) for groups of size 2 (Shrout and Fleiss, 1979).

    MSB = 2 * var(pair means) (ddof 1), MSW = sum((x - y)^2) / (2 G); ICC = (MSB - MSW) / (MSB + MSW).
    """
    G = x.size
    if G < 3:
        return float("nan")
    m = 0.5 * (x + y)
    msb = 2.0 * np.sum((m - m.mean()) ** 2) / (G - 1)
    msw = np.sum((x - y) ** 2) / (2.0 * G)
    return float((msb - msw) / (msb + msw)) if (msb + msw) > 0 else float("nan")


def _pair_metrics(a: np.ndarray, b: np.ndarray, fns: dict[str, Callable]) -> dict[str, float]:
    """Reply A used as the score for reply B; ICC on log(1 + length)."""
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    wpa = fns["weighted_pairwise_accuracy"](b, a) if (b.size >= 2 and np.ptp(b) > 0) else float("nan")
    return {
        "kendall_tau_b": _rank_corr(fns["kendall_tau_b"], b, a),
        "spearman": _rank_corr(fns["spearman"], b, a),
        "weighted_pairwise_acc": float(wpa),
        "icc_log": icc_from_pairs(np.log1p(a), np.log1p(b)),
    }


def _ceiling_row(
    scope: str, name: str, frame: pd.DataFrame, model_prompt_len: np.ndarray, fns: dict[str, Callable],
    n_boot: int, seed: int,
) -> dict:
    codes = frame.groupby(["prompt_hash", "model"], sort=False, observed=True).ngroup().to_numpy()
    sizes = np.bincount(codes)
    starts = np.cumsum(sizes) - sizes
    order = np.argsort(codes, kind="stable")
    lengths = frame["resp_len"].to_numpy()
    G = sizes.size
    rng = np.random.default_rng([seed, zlib.crc32(name.encode("utf-8"))])

    ia, ib = draw_pairs(order, starts, sizes, np.arange(G), rng)
    point = _pair_metrics(lengths[ia], lengths[ib], fns)
    icc = point["icc_log"]
    row = {
        "scope": scope,
        "model": name,
        "n_groups": int(G),
        "n_rows": int(len(frame)),
        "median_group_size": float(np.median(sizes)),
        "median_prompt_len_groups": float(np.median(frame["prompt_len"].to_numpy()[order[starts]])),
        "median_prompt_len_model": float(np.median(model_prompt_len)) if model_prompt_len.size else float("nan"),
        **point,
        "normalized_batch_regret": 2.0 * (1.0 - point["weighted_pairwise_acc"]),
        "within_var_share_log": 1.0 - icc,
        "tau_ceiling_gauss": float(2.0 / np.pi * np.arcsin(np.sqrt(np.clip(icc, 0.0, 1.0)))) if np.isfinite(icc) else float("nan"),
    }
    if n_boot > 0:
        boot = []
        for _ in range(n_boot):
            groups = rng.integers(0, G, size=G)
            a, b = draw_pairs(order, starts, sizes, groups, rng)
            boot.append(_pair_metrics(lengths[a], lengths[b], fns))
        boot_df = pd.DataFrame(boot)
        for key in ("kendall_tau_b", "spearman", "weighted_pairwise_acc", "icc_log"):
            lo, hi = np.nanpercentile(boot_df[key].to_numpy(), [2.5, 97.5]) if boot_df[key].notna().any() else (np.nan, np.nan)
            row[f"{key}_lo"], row[f"{key}_hi"] = float(lo), float(hi)
    return row


NOISE_DEFINITIONS = {
    "pair": "one random pair of replies per (prompt_hash, model) group; A is the score, B the label",
    "kendall_tau_b": "Kendall tau-b between A and B lengths",
    "spearman": "Spearman correlation between A and B lengths",
    "weighted_pairwise_acc": "pairwise accuracy of A ranking B, pairs weighted by |B_i - B_j|",
    "normalized_batch_regret": "2 * (1 - weighted_pairwise_acc)",
    "icc_log": "ICC(1) of log(1 + length) from the pairs (Shrout and Fleiss, 1979)",
    "within_var_share_log": "1 - icc_log: share of log-length variance due to resampling",
    "tau_ceiling_gauss": "(2/pi) arcsin(sqrt(icc_log)): Kendall tau of the best prompt-only predictor "
    "under a Gaussian random-effects model in log space",
    "median_prompt_len_groups": "median prompt_len over the repeated-prompt groups",
    "median_prompt_len_model": "median prompt_len over all processed rows of the model (or all models)",
    "ci": "_lo/_hi: 2.5/97.5 percentiles of a bootstrap over groups, fresh random pair per group",
    "pooled": "all groups of all models; includes between-model differences",
}


def noise_ceiling(
    dups: pd.DataFrame, df: pd.DataFrame, fns: dict[str, Callable], min_groups: int = 50, n_boot: int = 200, seed: int = 0
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Noise-ceiling rows for every model with >= min_groups repeated-prompt groups, plus pooled.

    Returns (rows, {skipped model: n_groups}).
    """
    cols = ["scope", "model", "n_groups", "n_rows"]
    if dups.empty:
        return pd.DataFrame(columns=cols), {}
    n_groups = dups.groupby("model", observed=True)["prompt_hash"].nunique().sort_values(ascending=False)
    rows, skipped = [], {}
    for model, g in n_groups.items():
        if g < min_groups:
            skipped[str(model)] = int(g)
            continue
        frame = dups[dups["model"] == model]
        plen = df.loc[df["model"] == model, "prompt_len"].to_numpy()
        rows.append(_ceiling_row("model", str(model), frame, plen, fns, n_boot, seed))
    rows.append(_ceiling_row("pooled", POOLED, dups, df["prompt_len"].to_numpy(), fns, n_boot, seed))
    return pd.DataFrame(rows), skipped


# ----------------------------------------------------------------------------- cross-model


def cross_model_corr(df: pd.DataFrame, models: list[str], spearman_fn: Callable, min_shared: int = 30) -> pd.DataFrame:
    """Spearman of resp_len between each pair of models on the prompts both answered."""
    sub = df[df["model"].isin(models)].drop_duplicates(["prompt_hash", "model"])
    wide = sub.pivot(index="prompt_hash", columns="model", values="resp_len")
    plen = sub.groupby("prompt_hash")["prompt_len"].first().reindex(wide.index).to_numpy()
    rows = []
    for a, b in itertools.combinations([m for m in models if m in wide.columns], 2):
        mask = (wide[a].notna() & wide[b].notna()).to_numpy()
        x = wide[a].to_numpy()[mask].astype(float)
        y = wide[b].to_numpy()[mask].astype(float)
        enough = mask.sum() >= min_shared
        rows.append(
            {
                "model_a": a,
                "model_b": b,
                "n_shared": int(mask.sum()),
                "spearman": _rank_corr(spearman_fn, x, y) if enough else np.nan,
                "median_prompt_len_shared": float(np.median(plen[mask])) if mask.any() else np.nan,
            }
        )
    return pd.DataFrame(rows, columns=["model_a", "model_b", "n_shared", "spearman", "median_prompt_len_shared"])


# ----------------------------------------------------------------------------- summary + driver


def _split_stats(frame: pd.DataFrame) -> dict:
    return {
        "rows": int(len(frame)),
        "models": int(frame["model"].nunique()),
        "unique_prompts": int(frame["prompt_hash"].nunique()),
        "resp_len_mean": float(frame["resp_len"].mean()) if len(frame) else None,
        "resp_len_median": float(frame["resp_len"].median()) if len(frame) else None,
        "prompt_len_median": float(frame["prompt_len"].median()) if len(frame) else None,
    }


def _to_jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        return None if not np.isfinite(obj) else float(obj)
    if obj is pd.NA:
        return None
    return obj


def analyze(
    data_dir: str | Path,
    out_dir: str | Path,
    top_k: int = 6,
    min_groups: int = 50,
    n_boot: int = 200,
    min_shared: int = 30,
    seed: int = 0,
    verbose: bool = True,
) -> dict:
    """Write all analysis outputs to `out_dir`; return the data summary dict."""
    data_dir, out = Path(data_dir), Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    fns, metrics_source = _metric_functions()
    df = load_processed(data_dir)
    prep_path = data_dir / "prep_stats.json"
    prep = json.loads(prep_path.read_text()) if prep_path.exists() else {}

    summary = summarize_models(df, fns["spearman"])
    summary.to_csv(out / "per_model_summary.csv", index=False, float_format="%.6g")
    top = summary["model"].head(top_k).tolist()
    plot_length_hist(df, top, summary, out / "length_hist")

    dup_path = data_dir / "duplicates.parquet"
    dups = pd.read_parquet(dup_path) if dup_path.exists() else pd.DataFrame(columns=["prompt_hash", "model", "prompt_len", "resp_len"])
    ceiling, skipped = noise_ceiling(dups, df, fns, min_groups=min_groups, n_boot=n_boot, seed=seed)
    ceiling.to_csv(out / "noise_ceiling.csv", index=False, float_format="%.6g")
    ceiling_json = {
        "settings": {"seed": seed, "n_boot": n_boot, "min_groups": min_groups, "metrics_source": metrics_source},
        "definitions": NOISE_DEFINITIONS,
        "rows": ceiling.to_dict(orient="records"),
        "skipped_models_n_groups": skipped,
    }
    (out / "noise_ceiling.json").write_text(json.dumps(_to_jsonable(ceiling_json), indent=2))

    cross = cross_model_corr(df, top, fns["spearman"], min_shared=min_shared)
    cross.to_csv(out / "cross_model_corr.csv", index=False, float_format="%.6g")

    data_summary = {
        "data_dir": str(data_dir),
        "label_tokenizer": prep.get("label_tokenizer"),
        "splits": {s: _split_stats(df[df["split"] == s]) for s in SPLITS},
        "total": _split_stats(df),
        "funnel": prep.get("funnel"),
        "duplicates": prep.get("duplicates"),
        "cap_suspect_models": {
            r.model: {"cap_len_est": r.cap_len_est, "cap_excess_share": r.cap_excess_share}
            for r in summary.itertuples() if r.cap_suspect
        },
        "top_k_models": top,
        "metrics_source": metrics_source,
    }
    (out / "data_summary.json").write_text(json.dumps(_to_jsonable(data_summary), indent=2))
    if verbose:
        _print_report(summary, ceiling, cross, data_summary, out)
    return data_summary


def _print_report(summary: pd.DataFrame, ceiling: pd.DataFrame, cross: pd.DataFrame, ds: dict, out: Path) -> None:
    with pd.option_context("display.width", 160, "display.max_columns", 20, "display.precision", 3):
        print("Per-model summary")
        cols = ["model", "n_total", "resp_len_median", "resp_len_p99", "modal_len", "modal_share", "cap_suspect", "cap_len_est", "spearman_prompt_resp"]
        print(summary[cols].head(15).to_string(index=False))
        if len(ceiling) and "kendall_tau_b" in ceiling:
            print("\nNoise ceiling (one random pair per (prompt, model) group)")
            cols = ["model", "n_groups", "median_prompt_len_groups", "median_prompt_len_model", "kendall_tau_b", "weighted_pairwise_acc", "icc_log", "tau_ceiling_gauss"]
            print(ceiling[cols].to_string(index=False))
        if len(cross):
            print(f"\nCross-model Spearman on shared prompts: median {cross['spearman'].median():.3f} over {cross['spearman'].notna().sum()} pairs")
    print(f"\nWrote analysis to {out} (metrics: {ds['metrics_source']})")


def main(argv: list[str] | None = None) -> dict:
    p = argparse.ArgumentParser(description="Analyze the processed LMSYS-Chat-1M length data.")
    p.add_argument("--data_dir", default="data/processed")
    p.add_argument("--out_dir", default="results/analysis")
    p.add_argument("--top_k", type=int, default=6, help="models in the histogram and cross-model table")
    p.add_argument("--min_groups", type=int, default=50, help="min repeated-prompt groups for a per-model noise ceiling")
    p.add_argument("--n_boot", type=int, default=200, help="bootstrap replicates for noise-ceiling CIs (0 = none)")
    p.add_argument("--min_shared", type=int, default=30, help="min shared prompts for a cross-model correlation")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)
    return analyze(
        args.data_dir, args.out_dir, top_k=args.top_k, min_groups=args.min_groups, n_boot=args.n_boot,
        min_shared=args.min_shared, seed=args.seed,
    )


if __name__ == "__main__":
    main()
