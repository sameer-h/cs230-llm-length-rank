"""Evaluate response-length predictions as distributions: CRPS, interval coverage, NLL, Kendall tau.

Reads `<preds_dir>/<run>/<split>.parquet` (plus `<split>_probs.npy` and `meta.json` when
present) for each run and classifies it by what it predicts:

* distribution runs (a probability file exists): CRPS, 50% / 90% central-interval coverage,
  censored bin NLL, MAE of the predicted median, Kendall tau of the predicted mean (the
  run's score) and, for reference, of the predicted median;
* point runs (a `pred_len` column, or an mse_log / l1 run whose meta.json lets us rebuild
  it): CRPS of the point forecast (= absolute error on [1, cap]), Kendall tau;
* rank-only runs (anything else, e.g. ListMLE or random scores): Kendall tau only.

CRPS is computed on [1, cap] in tokens for every run, so distribution heads and point
regressors are compared on one proper scoring rule (Gneiting and Raftery 2007). Censored
responses (flag or length >= cap) are scored as "longer than the cap".
Log-normal runs are an explicit exception: exact observations, uncapped predictions and
analytic full-support CRPS. They cannot be combined with cap-aware runs in one comparison.

Multi-response test sets (several rows per prompt_hash): CRPS, NLL and coverage average over
all responses, and Kendall tau compares each prompt's score with the prompt's mean observed
length (censored lengths counted at the cap). With one response per prompt this is the
usual tau against the observed (cap-clipped) length.

Usage:
    python -m lenrank.eval_dist --preds_dir results/preds \
        --runs db_dist db_l1 db_mse_log db_listmle --model vicuna-13b --cap 2048 \
        --data_dir data/processed --out_dir results/eval_v2

Outputs in --out_dir: metrics.csv, coverage_curve.csv, table_rows.tex (booktabs rows),
calibration.{pdf,png} (nominal vs observed central-interval coverage), eval_meta.json.
"""
from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kendalltau
from scipy.special import ndtr

from lenrank import dist as D
from lenrank import gaussian as G
from lenrank import lognormal as LN
from lenrank import logt as T
from lenrank.evaluate import DISPLAY as _BASE_DISPLAY
from lenrank.evaluate import PALETTE

DISPLAY = {
    **_BASE_DISPLAY,
    "db_dist": "DistilBERT, 64-bin censored NLL",
    "db_l1": "DistilBERT, L1 (SSJF)",
}
METRIC_COLUMNS = ["run", "method", "kind", "n", "n_prompts", "responses_per_prompt", "censored_share",
                  "crps", "crps_se", "mae", "coverage_90", "coverage_50", "nll", "kendall_tau_b",
                  "kendall_tau_b_median", "mean_pred", "mean_obs_capped", "negative_length_probability",
                  "nll_convention", "evaluation_policy", "mean_obs"]
DEFAULT_LEVELS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]


def display(run: str) -> str:
    return DISPLAY.get(run, run)


# --------------------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------------------


def _lookup_columns(df: pd.DataFrame, data_dir: Path | None, split: str, cols: list[str]) -> pd.DataFrame:
    """Fill missing columns (prompt_hash, censored) from the processed split by conversation_id."""
    missing = [c for c in cols if c not in df.columns]
    if not missing or data_dir is None:
        return df
    path = Path(data_dir).expanduser() / f"{split}.parquet"
    if not path.exists():
        print(f"[eval_dist] warning: {path} not found; cannot look up {missing}")
        return df
    import pyarrow.parquet as pq

    avail = [c for c in missing if c in pq.read_schema(path).names]
    if not avail:
        return df
    src = pd.read_parquet(path, columns=["conversation_id", *avail]).drop_duplicates("conversation_id")
    src = src.set_index("conversation_id")
    df = df.copy()
    for c in avail:
        df[c] = df["conversation_id"].map(src[c]).to_numpy()
    return df


def _rebuild_pred_len(df: pd.DataFrame, meta: dict) -> np.ndarray | None:
    """pred_len for point runs written before the column existed (from meta.json)."""
    loss = meta.get("loss")
    s = df["score"].to_numpy(np.float64)
    if loss == "mse_log" and meta.get("target_log1p_std") is not None:
        return np.expm1(s * float(meta["target_log1p_std"]) + float(meta["target_log1p_mean"]))
    if loss == "l1" and meta.get("l1_scale") is not None:
        return s * float(meta["l1_scale"])
    return None


def load_run(preds_dir: Path, run: str, split: str, data_dir: Path | None, model: str | None, cap: float) -> dict | None:
    """Predictions of one run restricted to `model`, with labels, flags and (for dist) probs."""
    rdir = preds_dir / run
    path = rdir / f"{split}.parquet"
    if not path.exists():
        print(f"[eval_dist] warning: missing {path}; skipping run {run}")
        return None
    df = pd.read_parquet(path)
    meta = json.loads((rdir / "meta.json").read_text()) if (rdir / "meta.json").exists() else {}
    probs_path = rdir / f"{split}_probs.npy"
    probs = np.load(probs_path) if probs_path.exists() else None
    if probs is not None and len(probs) != len(df):
        raise ValueError(f"{probs_path} has {len(probs)} rows but {path} has {len(df)}")

    df = _lookup_columns(df, data_dir, split, ["prompt_hash", "censored"])
    if "pred_len" not in df.columns and probs is None:
        rebuilt = _rebuild_pred_len(df, meta)
        if rebuilt is not None:
            df["pred_len"] = rebuilt

    keep = np.ones(len(df), dtype=bool)
    if model is not None and "model" in df.columns:
        keep = (df["model"] == model).to_numpy()
        if not keep.any():
            print(f"[eval_dist] warning: run {run} has no rows for model {model!r}; skipping")
            return None
    df = df[keep].reset_index(drop=True)
    probs = None if probs is None else probs[keep]

    kind = "dist" if probs is not None else ("gaussian" if {"pred_mean", "pred_sigma"} <= set(df.columns)
                                             else ("logt" if {"pred_logt_mu", "pred_logt_sigma"} <= set(df.columns)
                                                   else ("point" if "pred_len" in df.columns else "rank")))
    if {"pred_lognormal_mu", "pred_lognormal_sigma"} <= set(df.columns):
        if probs is not None or (meta.get("loss") != "lognormal_censored"
                                 and meta.get("evaluation_policy") not in LN.EVALUATION_POLICIES):
            raise ValueError(f"run {run}: inconsistent lognormal prediction/evaluation policy")
        if meta.get("evaluation_policy") == LN.CAP_POLICY and (
                meta.get("cap") is None or not np.isclose(float(meta["cap"]), cap)):
            raise ValueError(f"run {run}: cap-aware CRPS requires the saved cap, not --cap {cap:g}")
        kind = "lognormal"
    if meta.get("loss") in ("gaussian_censored", "lognormal_censored"):
        run_cap = meta.get("cap", meta.get("args", {}).get("cap"))
        if run_cap is None or float(run_cap) != cap:
            raise ValueError(f"run {run}: cap differs from the censored model's training cap")
        G.observations(df["resp_len"], cap, df["censored"] if "censored" in df else None)
    edges = None
    if kind == "dist":
        run_cap = float(meta.get("cap", cap))
        if not np.isclose(run_cap, cap):
            raise ValueError(f"run {run} was trained with cap {run_cap:g} but --cap is {cap:g}; "
                             "CRPS ranges would differ, so rerun with the run's cap")
        edges = np.asarray(meta["dist_edges"], dtype=np.float64) if meta.get("dist_edges") else D.make_log_bins(cap, probs.shape[1])
        if len(edges) != probs.shape[1]:
            raise ValueError(f"run {run}: {probs.shape[1]} probability columns but {len(edges)} bin edges")
    elif kind == "point" and meta.get("loss") == "l1" and meta.get("cap") is not None and not np.isclose(float(meta["cap"]), cap):
        print(f"[eval_dist] warning: run {run} used cap {float(meta['cap']):g} in training; evaluating at {cap:g}")
    return {"run": run, "df": df, "probs": probs, "edges": edges, "kind": kind, "meta": meta}


def evaluation_policy(r: dict) -> str:
    if r["kind"] != "lognormal" or r.get("meta", {}).get("loss") == "lognormal_censored":
        return LN.CAP_POLICY
    policy = r.get("meta", {}).get("evaluation_policy", LN.POLICY)
    if policy not in LN.EVALUATION_POLICIES:
        raise ValueError("unsupported lognormal evaluation policy")
    return policy


def require_compatible_policies(runs: list[dict]) -> str:
    policies = {evaluation_policy(r) for r in runs}
    if len(policies) != 1:
        raise ValueError("cannot compare full-support exact-observation metrics with cap-aware metrics")
    return policies.pop()


def align(runs: list[dict]) -> list[dict]:
    """Restrict every run to the conversation ids all runs share (same rows for every metric)."""
    common = set(runs[0]["df"]["conversation_id"])
    for r in runs[1:]:
        common &= set(r["df"]["conversation_id"])
    n_max = max(len(r["df"]) for r in runs)
    if len(common) < n_max:
        print(f"[eval_dist] warning: aligned on {len(common)} of {n_max} rows (runs cover different rows)")
    out = []
    for r in runs:
        m = r["df"]["conversation_id"].isin(common).to_numpy()
        out.append({**r, "df": r["df"][m].reset_index(drop=True), "probs": None if r["probs"] is None else r["probs"][m]})
    return out


def share_columns(runs: list[dict], cols: tuple[str, ...] = ("prompt_hash", "censored")) -> list[dict]:
    """Copy prompt_hash / censored by conversation_id from runs that have them to runs that do not.

    Rank-only and older prediction files lack these columns; without this, a multi-response
    test set would be grouped by prompt for some runs and by row for others.
    """
    out = [dict(r) for r in runs]
    for c in cols:
        src = next((r["df"] for r in runs if c in r["df"].columns), None)
        if src is None:
            continue
        lookup = src.drop_duplicates("conversation_id").set_index("conversation_id")[c]
        for r in out:
            if c not in r["df"].columns:
                df = r["df"].copy()
                df[c] = df["conversation_id"].map(lookup).to_numpy()
                if c == "censored" and df[c].isna().any():
                    continue  # partial flags would be ambiguous; fall back to resp_len >= cap
                r["df"] = df
    return out


# --------------------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------------------


def prompt_keys(df: pd.DataFrame) -> np.ndarray:
    """Integer prompt id per row: (model, prompt_hash), or one prompt per row without hashes."""
    if "prompt_hash" in df.columns and df["prompt_hash"].notna().all():
        key = df["prompt_hash"].astype(str)
        if "model" in df.columns:
            key = df["model"].astype(str) + "\x1f" + key
    else:
        key = df["conversation_id"].astype(str)
    return pd.factorize(key)[0]


def _group_mean(codes: np.ndarray, x: np.ndarray) -> np.ndarray:
    counts = np.bincount(codes)
    return np.bincount(codes, weights=x) / np.maximum(counts, 1)


def per_prompt_tau(codes: np.ndarray, y_eff: np.ndarray, score: np.ndarray) -> float:
    """Kendall tau-b between per-prompt mean score and per-prompt mean observed length."""
    if codes.max(initial=-1) < 1:
        return float("nan")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return float(kendalltau(_group_mean(codes, y_eff), _group_mean(codes, score)).statistic)


def clustered_se(codes: np.ndarray, x: np.ndarray) -> float:
    """Standard error of the mean of x when rows are clustered by prompt."""
    g = _group_mean(codes, x)
    return float(g.std(ddof=1) / np.sqrt(g.size)) if g.size > 1 else float("nan")


def evaluate_run(r: dict, cap: float, levels: list[float]) -> tuple[dict, np.ndarray | None]:
    """Metrics row and (for distribution runs) the coverage at each nominal level."""
    df, kind = r["df"], r["kind"]
    y = df["resp_len"].to_numpy(np.float64)
    cens = D.censored_flags(y, cap, df["censored"].to_numpy() if "censored" in df.columns else None)
    if r.get("meta", {}).get("loss") in ("gaussian_censored", "lognormal_censored"):
        y, cens = G.observations(y, cap, df["censored"].to_numpy() if "censored" in df else None)
    policy = evaluation_policy(r)
    y_eff = y if policy == LN.POLICY else np.where(cens, cap, y)
    codes = prompt_keys(df)
    n_prompts = int(codes.max(initial=-1) + 1)
    row = {"run": r["run"], "method": display(r["run"]), "kind": kind, "n": int(len(df)), "n_prompts": n_prompts,
           "responses_per_prompt": len(df) / max(n_prompts, 1), "censored_share": float(cens.mean()),
           "mean_obs_capped": float(np.where(cens, cap, y).mean()), "mean_obs": float(y.mean()),
           "evaluation_policy": policy}
    row["kendall_tau_b"] = per_prompt_tau(codes, y_eff, df["score"].to_numpy(np.float64))
    curve = None
    if kind == "dist":
        P, e = r["probs"], r["edges"]
        per_row = D.crps(P, y, e, cap, cens, reduction="none")
        cov = D.coverage(P, y, e, cap, cens, level=[0.5, 0.9])
        curve = D.coverage(P, y, e, cap, cens, level=levels)
        median = D.quantiles(P, e, 0.5)
        row.update(crps=float(per_row.mean()), crps_se=clustered_se(codes, per_row),
                   mae=D.crps(median, y, None, cap, cens), coverage_50=float(cov[0]), coverage_90=float(cov[1]),
                   nll=D.censored_nll(P, y, e, cens), mean_pred=float(D.mean_length(P, e).mean()),
                   kendall_tau_b_median=per_prompt_tau(codes, y_eff, median))
    elif kind == "gaussian":
        mu = df["pred_mean"].to_numpy(np.float64)
        sigma = df["pred_sigma"].to_numpy(np.float64)
        per_row = G.crps(mu, sigma, y, cap, cens)
        cov = G.coverage(mu, sigma, y, cap, cens, [0.5, 0.9])
        curve = G.coverage(mu, sigma, y, cap, cens, levels)
        is_censored = r.get("meta", {}).get("loss") == "gaussian_censored"
        nll = G.censored_nll(mu, sigma, y, cap, cens) if is_censored else G.nll(mu, sigma, y)
        convention = "right-censored Gaussian token density/survival, full constant" if is_censored else "uncensored Gaussian density, no constant"
        row.update(crps=float(per_row.mean()), crps_se=clustered_se(codes, per_row),
                   mae=D.crps(mu, y, None, cap, cens), coverage_50=float(cov[0]), coverage_90=float(cov[1]),
                   nll=nll, nll_convention=convention,
                   mean_pred=float(G.capped_mean(mu, sigma, cap).mean()),
                   negative_length_probability=float(ndtr(-mu / sigma).mean()),
                   kendall_tau_b_median=per_prompt_tau(codes, y_eff, mu))
    elif kind == "lognormal":
        mu = df["pred_lognormal_mu"].to_numpy(np.float64)
        sigma = df["pred_lognormal_sigma"].to_numpy(np.float64)
        eval_cap = cap if policy == LN.CAP_POLICY else None
        per_row = LN.crps(mu, sigma, y, cap=eval_cap, censored=cens)
        cov = LN.coverage(mu, sigma, y, [0.5, 0.9], cap=eval_cap, censored=cens)
        curve = LN.coverage(mu, sigma, y, levels, cap=eval_cap, censored=cens)
        is_censored = r.get("meta", {}).get("loss") == "lognormal_censored"
        median = LN.quantiles(mu, sigma, [0.5], cap if is_censored else None)[:, 0]
        mae = D.crps(median, y, None, cap, cens) if eval_cap is not None else float(np.abs(y - median).mean())
        nll = LN.censored_nll(mu, sigma, y, cap, cens) if is_censored else LN.nll(mu, sigma, y)
        convention = ("right-censored log-normal token density/survival, Jacobian and full constant" if is_censored
                      else LN.NLL_CONVENTION)
        row.update(crps=float(per_row.mean()), crps_se=clustered_se(codes, per_row),
                   mae=mae, coverage_50=float(cov[0]), coverage_90=float(cov[1]),
                   nll=nll, nll_convention=convention,
                   mean_pred=float((LN.capped_mean(mu, sigma, cap) if is_censored else LN.mean(mu, sigma)).mean()),
                   negative_length_probability=0.0, kendall_tau_b_median=per_prompt_tau(codes, y_eff, median))
    elif kind == "logt":
        mu = df["pred_logt_mu"].to_numpy(np.float64)
        sigma = df["pred_logt_sigma"].to_numpy(np.float64)
        per_row = T.crps(mu, sigma, y, cap, cens)
        cov = T.coverage(mu, sigma, y, cap, cens, [0.5, 0.9])
        curve = T.coverage(mu, sigma, y, cap, cens, levels)
        median = np.clip(np.exp(mu), 1.0, cap)
        row.update(crps=float(per_row.mean()), crps_se=clustered_se(codes, per_row),
                   mae=D.crps(median, y, None, cap, cens), coverage_50=float(cov[0]), coverage_90=float(cov[1]),
                   mean_pred=float(T.censored_mean(mu, sigma, cap).mean()),
                   kendall_tau_b_median=per_prompt_tau(codes, y_eff, median))
    elif kind == "point":
        yhat = df["pred_len"].to_numpy(np.float64)
        per_row = D.crps(yhat, y, None, cap, cens, reduction="none")
        row.update(crps=float(per_row.mean()), crps_se=clustered_se(codes, per_row), mae=float(per_row.mean()),
                   mean_pred=float(np.clip(yhat, 1, cap).mean()))
    return row, curve


# --------------------------------------------------------------------------------------
# Outputs
# --------------------------------------------------------------------------------------


def _tex_escape(s: str) -> str:
    for a, b in (("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("_", r"\_"), ("#", r"\#")):
        s = s.replace(a, b)
    return s


def latex_rows(metrics: pd.DataFrame) -> str:
    """Booktabs body rows: method & CRPS & 90% cov. & 50% cov. & NLL & Kendall tau-b."""

    def fmt(v, spec: str, scale: float = 1.0) -> str:
        v = np.nan if v is None else float(v)
        return "--" if not np.isfinite(v) else format(scale * v, spec)

    lines = ["% columns: method & CRPS (tokens) & 90\\% coverage (\\%) & 50\\% coverage (\\%) "
             "& NLL (different conventions are not comparable) & Kendall $\\tau_b$"]
    for _, m in metrics.iterrows():
        cells = [_tex_escape(str(m["method"])), fmt(m["crps"], ".1f"), fmt(m["coverage_90"], ".1f", 100),
                 fmt(m["coverage_50"], ".1f", 100), fmt(m["nll"], ".3f"), fmt(m["kendall_tau_b"], ".3f")]
        lines.append("    " + " & ".join(cells) + " \\\\")
    return "\n".join(lines) + "\n"


def plot_calibration(curves: dict[str, np.ndarray], levels: list[float], out_dir: Path) -> None:
    """Nominal central-interval level vs observed coverage, one line per distribution run."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.size": 8, "axes.labelsize": 8, "legend.fontsize": 6.5,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "pdf.fonttype": 42,
    })
    fig, ax = plt.subplots(figsize=(2.6, 2.5), constrained_layout=True)
    ax.plot([0, 1], [0, 1], color="#a3a29e", linestyle="--", linewidth=1.0, zorder=1)
    ax.text(0.97, 0.90, "ideal", color="#52514e", fontsize=6.5, ha="right", va="top", rotation=45,
            rotation_mode="anchor", transform=ax.transData)
    lv = np.asarray(levels)
    for i, (run, cov) in enumerate(curves.items()):
        ax.plot(lv, cov, color=PALETTE[i % len(PALETTE)], linewidth=1.6, marker="o", markersize=3.5,
                markeredgecolor="white", markeredgewidth=0.6, label=display(run), zorder=3)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ticks = [0, 0.25, 0.5, 0.75, 1.0]
    ax.set_xticks(ticks, ["0", "25", "50", "75", "100"])
    ax.set_yticks(ticks, ["0", "25", "50", "75", "100"])
    ax.set_xlabel("Nominal central-interval level (%)")
    ax.set_ylabel("Observed coverage (%)")
    ax.grid(True, color="#e6e5e1", linewidth=0.6, zorder=0)
    ax.spines[["top", "right"]].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#8a8984")
    ax.tick_params(colors="#52514e")
    if len(curves) > 1:  # below the axes, so long method names never cover the curves
        fig.set_figheight(2.5 + 0.16 * len(curves))
        fig.legend(loc="outside lower center", frameon=False, handlelength=1.4, ncol=1)
    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"calibration.{ext}", dpi=300)
    plt.close(fig)


def main(argv: list[str] | None = None) -> pd.DataFrame:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--preds_dir", type=Path, default=Path("results/preds"))
    p.add_argument("--runs", nargs="+", required=True, help="run directories under preds_dir")
    p.add_argument("--model", default=None, help="answering LLM to evaluate (default: all rows)")
    p.add_argument("--split", default="test")
    p.add_argument("--cap", type=float, default=2048, help="CRPS range [1, cap]; lengths >= cap are censored")
    p.add_argument("--data_dir", type=Path, default=None,
                   help="processed split, used to look up prompt_hash / censored when prediction files lack them")
    p.add_argument("--levels", nargs="+", type=float, default=DEFAULT_LEVELS, help="nominal levels for the calibration curve")
    p.add_argument("--no_align", action="store_true", help="evaluate each run on all its rows instead of the shared rows")
    p.add_argument("--out_dir", type=Path, default=Path("results/eval_v2"))
    args = p.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    runs = [r for r in (load_run(args.preds_dir, run, args.split, args.data_dir, args.model, args.cap) for run in args.runs) if r]
    if not runs:
        raise SystemExit("[eval_dist] no runs to evaluate")
    policy = require_compatible_policies(runs)
    if not args.no_align and len(runs) > 1:
        runs = align(runs)
    runs = share_columns(runs)
    if any("prompt_hash" not in r["df"].columns for r in runs):
        print("[eval_dist] note: some runs have no prompt_hash (pass --data_dir); their rows count as separate prompts")

    rows, curves = [], {}
    for r in runs:
        row, curve = evaluate_run(r, args.cap, args.levels)
        rows.append(row)
        if curve is not None:
            curves[r["run"]] = curve
    metrics = pd.DataFrame(rows).reindex(columns=METRIC_COLUMNS)
    metrics.to_csv(args.out_dir / "metrics.csv", index=False)
    curve_df = pd.DataFrame([{"run": k, "level": lv, "coverage": c} for k, v in curves.items() for lv, c in zip(args.levels, v)],
                            columns=["run", "level", "coverage"])
    curve_df.to_csv(args.out_dir / "coverage_curve.csv", index=False)
    (args.out_dir / "table_rows.tex").write_text(latex_rows(metrics))
    if curves:
        plot_calibration(curves, args.levels, args.out_dir)
    else:
        print("[eval_dist] no distribution runs; calibration figure skipped")
    meta = {"preds_dir": str(args.preds_dir), "runs": [r["run"] for r in runs], "kinds": {r["run"]: r["kind"] for r in runs},
            "model": args.model, "split": args.split, "cap": args.cap, "levels": args.levels,
            "aligned": not args.no_align, "n_rows": int(metrics["n"].max()), "evaluation_policy": policy}
    (args.out_dir / "eval_meta.json").write_text(json.dumps(meta, indent=2))

    show = metrics[["method", "kind", "n", "n_prompts", "crps", "mae", "coverage_90", "coverage_50", "nll",
                    "kendall_tau_b", "kendall_tau_b_median"]]
    print(show.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print(f"[eval_dist] wrote {args.out_dir}")
    return metrics


if __name__ == "__main__":
    main()
