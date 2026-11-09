"""Length statistics of the Qwen generations and the measured cost of the generation budget.

Test stage (1,000 prompts x 20 responses):
* length mean / median / p90 / p99 / max and the censored share (responses at the cap);
* variance of y = log(1 + L) split into between-prompt and within-prompt parts with a one-way
  random-effects ANOVA; ICC(1) = var_between / (var_between + var_within) (Shrout and Fleiss,
  1979), using the unbalanced-design group size n0 when prompts have different counts;
* resampling ceiling: Kendall tau-b across prompts between response 0 and response 1 (how
  well one draw ranks another), and between the per-prompt mean of responses 1..19 and
  response 0 (close to the best any prompt-only point predictor can do against single
  draws; slightly below it because 19 draws only estimate the mean). Percentile bootstrap
  intervals resample prompts. For comparison, the values a Gaussian random-effects model
  with the estimated ICC implies (Greiner's relation tau = (2 / pi) arcsin(rho); Kendall, 1948).
  Censored lengths enter at the cap, so all of these are computed on the observed lengths.

Throughput (throughput.csv written by lenrank.gen.generate): tokens/s and generations/s per
stage and backend, and the projected GPU-hours for the full design (122,000 generations,
plus 4,000 for val), from the test-stage rate and, where measured, the per-stage rates.

Outputs in --out_dir: gen_summary.json, per_prompt_test.csv, stage_summary.csv,
throughput_summary.csv, length_hist_test.{pdf,png}.

CLI:
    python -m lenrank.gen.analyze_gen --gen_dir data/qwen_gen --out_dir results/analysis_qwen
"""
from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from lenrank.gen import BUDGET_MAIN, BUDGET_VAL, STAGE_ORDER, STAGES, read_stage, read_stage_config

COLUMNS = ["prompt_hash", "rank", "sample_idx", "prompt_len_qwen", "input_len", "resp_len", "finish_reason", "censored"]

# Figure style, matching lenrank.data.analyze: sized for ~0.45 of a LaTeX text width.
INK = "#0b0b0b"
INK_MUTED = "#52514e"
SERIES = "#2a78d6"
FIG_WIDTH_IN = 3.1
_RC = {
    "font.family": "sans-serif", "font.size": 8, "axes.labelsize": 8.5, "xtick.labelsize": 7.5,
    "ytick.labelsize": 7, "axes.linewidth": 0.6, "axes.edgecolor": INK_MUTED, "axes.labelcolor": INK,
    "text.color": INK, "xtick.color": INK_MUTED, "ytick.color": INK_MUTED, "xtick.major.width": 0.6,
    "xtick.minor.width": 0.4, "xtick.major.size": 3.0, "xtick.minor.size": 1.5,
    "pdf.fonttype": 42, "ps.fonttype": 42,
}


def _kendall(a: np.ndarray, b: np.ndarray) -> float:
    from scipy.stats import kendalltau

    if a.size < 3 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return float("nan")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return float(kendalltau(a, b, variant="b").statistic)


def _greiner(rho: float) -> float:
    """Kendall tau of a bivariate normal with correlation rho."""
    return float(2.0 / np.pi * np.arcsin(np.clip(rho, -1.0, 1.0))) if np.isfinite(rho) else float("nan")


def length_stats(lengths: np.ndarray, censored: np.ndarray) -> dict:
    L = np.asarray(lengths, dtype=np.float64)
    if L.size == 0:
        return {"n": 0}
    q50, q90, q99 = np.percentile(L, [50, 90, 99])
    return {"n": int(L.size), "mean": float(L.mean()), "median": float(q50), "p90": float(q90), "p99": float(q99),
            "max": int(L.max()), "censored_share": float(np.mean(censored))}


def variance_decomposition(y: np.ndarray, groups: np.ndarray) -> dict:
    """One-way random-effects ANOVA of y by group; works for unequal group sizes.

    MSB = SSB / (G - 1), MSW = SSW / (N - G), n0 = (N - sum n_g^2 / N) / (G - 1),
    var_between = max((MSB - MSW) / n0, 0), var_within = MSW, ICC(1) = var_between / (sum).
    The SS shares are the plain descriptive split of the total sum of squares.
    """
    y = np.asarray(y, dtype=np.float64)
    codes, g = np.unique(np.asarray(groups), return_inverse=True)
    G, N = codes.size, y.size
    if G < 2 or N <= G:
        return {"n_groups": int(G), "n": int(N)}
    n_g = np.bincount(g, minlength=G).astype(np.float64)
    mean_g = np.bincount(g, weights=y, minlength=G) / n_g
    grand = y.mean()
    ssb = float(np.sum(n_g * (mean_g - grand) ** 2))
    ssw = float(np.sum((y - mean_g[g]) ** 2))
    msb, msw = ssb / (G - 1), ssw / (N - G)
    n0 = (N - np.sum(n_g**2) / N) / (G - 1)
    var_b = max((msb - msw) / n0, 0.0)
    var_w = msw
    icc = var_b / (var_b + var_w) if var_b + var_w > 0 else float("nan")
    return {
        "n_groups": int(G), "n": int(N), "n0": float(n0), "total_var": float(y.var()),
        "var_between": float(var_b), "var_within": float(var_w), "icc": float(icc),
        "ss_share_between": ssb / (ssb + ssw) if ssb + ssw > 0 else float("nan"),
        "ss_share_within": ssw / (ssb + ssw) if ssb + ssw > 0 else float("nan"),
    }


def resampling_ceiling(df: pd.DataFrame, n_boot: int = 1000, seed: int = 0) -> dict:
    """Kendall tau of response 0 vs response 1, and of mean(responses 1..) vs response 0."""
    wide = df.pivot(index="prompt_hash", columns="sample_idx", values="resp_len").sort_index(axis=1)
    if 0 not in wide.columns or 1 not in wide.columns:
        return {"n_prompts": 0}
    wide = wide[wide[0].notna() & wide[1].notna()]
    r0 = wide[0].to_numpy(np.float64)
    r1 = wide[1].to_numpy(np.float64)
    rest = wide.drop(columns=0)
    rest_mean = rest.mean(axis=1).to_numpy(np.float64)
    out = {"n_prompts": int(len(wide)), "n_rest_samples_median": float(rest.notna().sum(axis=1).median()),
           "tau_r0_r1": _kendall(r0, r1), "tau_mean_rest_r0": _kendall(rest_mean, r0)}
    if n_boot and len(wide) >= 3:
        rng = np.random.default_rng(seed)
        idx = rng.integers(0, len(wide), size=(n_boot, len(wide)))
        for key, (a, b) in {"tau_r0_r1": (r0, r1), "tau_mean_rest_r0": (rest_mean, r0)}.items():
            boots = np.array([_kendall(a[i], b[i]) for i in idx])
            boots = boots[np.isfinite(boots)]
            if boots.size:
                lo, hi = np.percentile(boots, [2.5, 97.5])
                out[f"{key}_ci95"] = [float(lo), float(hi)]
        out["n_boot"] = int(n_boot)
    return out


def per_prompt_table(df: pd.DataFrame) -> pd.DataFrame:
    y = np.log1p(df["resp_len"].to_numpy(np.float64))
    g = df.assign(log_len=y).groupby("prompt_hash", sort=False)
    out = g.agg(rank=("rank", "first"), prompt_len_qwen=("prompt_len_qwen", "first"), n=("resp_len", "size"),
                mean=("resp_len", "mean"), median=("resp_len", "median"), min=("resp_len", "min"),
                max=("resp_len", "max"), sd_log=("log_len", "std"), censored_share=("censored", "mean"))
    q = g["resp_len"].quantile([0.1, 0.9]).unstack()
    out["p10"], out["p90"] = q[0.1], q[0.9]
    return out.reset_index().sort_values("rank").reset_index(drop=True)


def throughput_summary(tp: pd.DataFrame, sessions: list[dict]) -> tuple[pd.DataFrame, dict]:
    """Rates per (stage, backend) and the projected cost of the full design."""
    if tp is None or tp.empty:
        return pd.DataFrame(), {"available": False}
    agg = tp.groupby(["stage", "backend"], sort=False).agg(
        chunks=("chunk", "size"), n_gen=("n_gen", "sum"), input_tokens=("input_tokens", "sum"),
        output_tokens=("output_tokens", "sum"), seconds=("seconds", "sum"), chunk_seconds=("chunk_seconds", "sum"),
        device=("device", "first"),
    ).reset_index()
    agg["tokens_per_s"] = agg["output_tokens"] / agg["seconds"]
    agg["gens_per_s"] = agg["n_gen"] / agg["seconds"]
    agg["gens_per_s_wall"] = agg["n_gen"] / agg["chunk_seconds"]
    agg["mean_resp_len"] = agg["output_tokens"] / agg["n_gen"]
    order = {s: i for i, s in enumerate(STAGE_ORDER)}
    agg = agg.sort_values("stage", key=lambda s: s.map(order).fillna(99)).reset_index(drop=True)

    # Reference rate: the test stage (all stages if it has no rows yet), backend with most generations.
    test = agg[agg["stage"] == "test"]
    pool = test if len(test) else agg
    ref_stage = "test" if len(test) else "all stages"
    ref_backend = str(pool.groupby("backend")["n_gen"].sum().idxmax())
    ref_rows = pool[pool["backend"] == ref_backend]
    rate = float(ref_rows["n_gen"].sum() / ref_rows["seconds"].sum())
    rate_wall = float(ref_rows["n_gen"].sum() / ref_rows["chunk_seconds"].sum())
    tok_rate = float(ref_rows["output_tokens"].sum() / ref_rows["seconds"].sum())
    # Steady state: drop each session's first chunk (one-time kernel compilation and warm-up).
    first = tp.groupby("session", sort=False).cumcount().to_numpy() == 0 if "session" in tp else np.zeros(len(tp), bool)
    steady = tp[~first & (tp["backend"] == ref_backend) & ((tp["stage"] == "test") if len(test) else True)]
    rate_steady = float(steady["n_gen"].sum() / steady["seconds"].sum()) if len(steady) else float("nan")

    hours_by_stage, rate_source = {}, {}
    for s in STAGE_ORDER:
        own = agg[(agg["stage"] == s) & (agg["backend"] == ref_backend)]
        r = float(own["n_gen"].sum() / own["seconds"].sum()) if len(own) else rate
        rate_source[s] = "measured" if len(own) else f"{ref_stage} rate"
        hours_by_stage[s] = STAGES[s].n_gen / r / 3600.0
    init = [x.get("init_seconds") for x in sessions if x.get("backend") == ref_backend and x.get("init_seconds") is not None]
    proj = {
        "available": True,
        "reference": {"stage": ref_stage, "backend": ref_backend, "device": str(ref_rows["device"].iloc[0]),
                      "n_gen": int(ref_rows["n_gen"].sum()), "gens_per_s": rate, "tokens_per_s": tok_rate,
                      "gens_per_s_wall": rate_wall, "gens_per_s_steady": rate_steady,
                      "n_gen_steady": int(steady["n_gen"].sum())},
        "budget_main": BUDGET_MAIN, "budget_val": BUDGET_VAL,
        "gpu_hours_main": BUDGET_MAIN / rate / 3600.0,
        "gpu_hours_main_plus_val": (BUDGET_MAIN + BUDGET_VAL) / rate / 3600.0,
        "gpu_hours_main_wall": BUDGET_MAIN / rate_wall / 3600.0,
        "gpu_hours_main_steady": BUDGET_MAIN / rate_steady / 3600.0 if rate_steady > 0 else float("nan"),
        "gpu_hours_by_stage": hours_by_stage, "stage_rate_source": rate_source,
        "gpu_hours_main_by_stage_rates": float(sum(v for k, v in hours_by_stage.items() if k != "val")),
        "backend_startup_seconds_mean": float(np.mean(init)) if init else None,
        "n_sessions": int(len(sessions)),
        "note": ("Projection = design generations / measured generations per second of generation calls "
                 "(wall: including tokenization and writing; steady: without each session's first chunk). Stages with n=1 or n=4 share less prefix "
                 "work than the n=20 test stage, so their measured rates are used once they exist. Backend "
                 "startup is paid once per session."),
    }
    return agg, proj


def plot_length_hist(lengths: np.ndarray, cap: int, censored_share: float, out_base: Path) -> list[Path]:
    """Response-length density on a log axis; dashed line = median, dotted line = cap."""
    import matplotlib as mpl
    from matplotlib.figure import Figure
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

    L = np.asarray(lengths, dtype=np.float64)
    edges = np.unique(np.rint(np.geomspace(1, max(cap, int(L.max()) if L.size else 2) + 1, 48))) - 0.5
    dens = np.histogram(L, bins=edges)[0] / max(L.size, 1) / np.diff(np.log10(edges))
    paths = []
    with mpl.rc_context(_RC):
        fig = Figure(figsize=(FIG_WIDTH_IN, 1.55))
        ax = fig.subplots()
        ax.stairs(dens, edges, fill=True, color=SERIES, alpha=0.22, linewidth=0)
        ax.stairs(dens, edges, color=SERIES, linewidth=0.8)
        if L.size:
            ax.axvline(np.median(L), color=INK_MUTED, linewidth=0.6, linestyle=(0, (3, 2)))
        ax.axvline(cap, color=INK_MUTED, linewidth=0.6, linestyle=(0, (1, 1.5)))
        ax.text(0.01, 0.95, f"n={L.size:,}\ncensored {censored_share:.1%}", transform=ax.transAxes,
                ha="left", va="top", fontsize=7, color=INK_MUTED)
        ax.set_xscale("log")
        ax.xaxis.set_major_locator(LogLocator(base=10))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.xaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10)))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_xlim(edges[0], edges[-1])
        ax.set_ylim(0, max(dens.max(), 1e-12) * 1.35)
        ax.set_yticks([])
        for side in ("left", "right", "top"):
            ax.spines[side].set_visible(False)
        ax.set_xlabel("response length (Qwen tokens)")
        ax.set_ylabel("density", fontsize=8)
        for ext in ("pdf", "png"):
            path = out_base.with_suffix(f".{ext}")
            fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.02)
            paths.append(path)
    return paths


def _jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        return None if not np.isfinite(obj) else float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


def analyze_gen(gen_dir: str | Path, out_dir: str | Path, n_boot: int = 1000, seed: int = 0, verbose: bool = True) -> dict:
    gen_dir, out = Path(gen_dir), Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    result: dict = {"gen_dir": str(gen_dir)}

    stage_rows = []
    for s in STAGE_ORDER:
        df = read_stage(gen_dir, s, columns=COLUMNS)
        if df is None:
            continue
        cfg = read_stage_config(gen_dir, s) or {}
        st = length_stats(df["resp_len"].to_numpy(), df["censored"].to_numpy())
        target = int(cfg.get("n_prompts", STAGES[s].n_prompts))
        stage_rows.append({"stage": s, "n_prompts": int(df["prompt_hash"].nunique()), "target_prompts": target,
                           "samples_per_prompt": STAGES[s].n_samples, "n_rows": int(len(df)),
                           **{k: v for k, v in st.items() if k != "n"},
                           "complete": int(df["prompt_hash"].nunique()) == target and len(df) == target * STAGES[s].n_samples})
    stages = pd.DataFrame(stage_rows)
    stages.to_csv(out / "stage_summary.csv", index=False, float_format="%.6g")
    result["stages"] = stage_rows

    test = read_stage(gen_dir, "test", columns=COLUMNS)
    if test is not None:
        cfg = read_stage_config(gen_dir, "test") or {}
        cap = int(cfg.get("settings", {}).get("max_tokens", 2048))
        L = test["resp_len"].to_numpy()
        stats = length_stats(L, test["censored"].to_numpy())
        vd = variance_decomposition(np.log1p(L.astype(np.float64)), test["prompt_hash"].to_numpy())
        ceil_ = resampling_ceiling(test, n_boot=n_boot, seed=seed)
        icc = vd.get("icc", float("nan"))
        m = ceil_.get("n_rest_samples_median", float("nan"))
        vb, vw = vd.get("var_between", float("nan")), vd.get("var_within", float("nan"))
        rho_rest = vb / np.sqrt((vb + vw / m) * (vb + vw)) if np.isfinite(m) and m > 0 and vb + vw > 0 else float("nan")
        gauss = {"tau_r0_r1": _greiner(icc), "tau_mean_rest_r0": _greiner(rho_rest),
                 "tau_true_mean_vs_draw": _greiner(np.sqrt(icc)) if np.isfinite(icc) else float("nan")}
        pp = per_prompt_table(test)
        pp.to_csv(out / "per_prompt_test.csv", index=False, float_format="%.6g")
        result["test"] = {
            "n_prompts": int(test["prompt_hash"].nunique()), "n_responses": int(len(test)), "cap": cap,
            "responses_per_prompt": [int(pp["n"].min()), int(pp["n"].max())],
            "length": stats,
            "finish_reason_counts": {str(k): int(v) for k, v in test["finish_reason"].value_counts().items()},
            "prompt_len_qwen_median": float(np.median(pp["prompt_len_qwen"])),
            "variance_log1p_length": vd,
            "within_prompt": {"sd_log_median": float(pp["sd_log"].median()),
                              "p90_over_p10_median": float((pp["p90"] / pp["p10"]).median())},
            "resampling_ceiling": ceil_,
            "gaussian_random_effects_implied": gauss,
        }
        plot_length_hist(L, cap, stats["censored_share"], out / "length_hist_test")

    filt = {}
    for split in ("test", "train", "val"):
        path = gen_dir / f"prompts_{split}.json"
        if path.exists():
            m = json.loads(path.read_text())
            filt[split] = {k: m.get(k) for k in ("n_unique", "n_scanned", "n_kept", "n_dropped_too_long", "max_prompt_tokens")}
            filt[split]["dropped_share_of_scanned"] = m["n_dropped_too_long"] / max(m["n_scanned"], 1)
    result["prompt_filter"] = filt

    tp_path = gen_dir / "throughput.csv"
    tp = pd.read_csv(tp_path) if tp_path.exists() else None
    sessions = []
    ses_path = gen_dir / "sessions.jsonl"
    if ses_path.exists():
        sessions = [json.loads(line) for line in ses_path.read_text().splitlines() if line.strip()]
    tps, proj = throughput_summary(tp, sessions)
    tps.to_csv(out / "throughput_summary.csv", index=False, float_format="%.6g")
    result["throughput"] = proj
    result["definitions"] = {
        "resp_len": "generated Qwen tokens including the end-of-turn token (decode steps)",
        "censored": "finish_reason == 'length' or resp_len >= cap",
        "tau_r0_r1": "Kendall tau-b across prompts between response 0 and response 1",
        "tau_mean_rest_r0": "Kendall tau-b between the mean of responses 1.. and response 0",
        "icc": "one-way random-effects ICC(1) of log(1 + resp_len) by prompt",
    }
    result = _jsonable(result)
    (out / "gen_summary.json").write_text(json.dumps(result, indent=2))
    if verbose:
        _print_report(result, tps, out)
    return result


def _print_report(res: dict, tps: pd.DataFrame, out: Path) -> None:
    for s in res["stages"]:
        print(f"[analyze_gen] {s['stage']}: {s['n_prompts']:,}/{s['target_prompts']:,} prompts, {s['n_rows']:,} rows, "
              f"median {s['median']:.0f}, p99 {s['p99']:.0f}, censored {s['censored_share']:.1%}"
              f"{'' if s['complete'] else ' (incomplete)'}")
    t = res.get("test")
    if t:
        vd, c = t["variance_log1p_length"], t["resampling_ceiling"]
        print(f"[analyze_gen] test: ICC(log length) {vd.get('icc', float('nan')):.3f}, within-prompt share "
              f"{vd.get('ss_share_within', float('nan')):.3f}; tau(r0, r1) {c.get('tau_r0_r1', float('nan')):.3f}, "
              f"tau(mean r1.., r0) {c.get('tau_mean_rest_r0', float('nan')):.3f}")
    p = res["throughput"]
    if p.get("available"):
        r = p["reference"]
        print(f"[analyze_gen] throughput ({r['stage']}, {r['backend']}, {r['device']}): {r['tokens_per_s']:,.0f} tok/s, "
              f"{r['gens_per_s']:.2f} gen/s -> {p['gpu_hours_main']:.1f} GPU-h for {p['budget_main']:,} generations "
              f"({p['gpu_hours_main_plus_val']:.1f} with val; {p['gpu_hours_main_wall']:.1f} wall)")
    print(f"[analyze_gen] wrote {out}")


def main(argv: list[str] | None = None) -> dict:
    p = argparse.ArgumentParser(description="Analyze Qwen generations: lengths, resampling ceiling, throughput.")
    p.add_argument("--gen_dir", default="data/qwen_gen")
    p.add_argument("--out_dir", default="results/analysis_qwen")
    p.add_argument("--n_boot", type=int, default=1000, help="bootstrap replicates over prompts (0 = none)")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)
    return analyze_gen(args.gen_dir, args.out_dir, n_boot=args.n_boot, seed=args.seed)


if __name__ == "__main__":
    main()
