"""Score saved predictions: ranking metrics and simulated scheduling latency.

Reads `results/preds/<run>/<split>.parquet` for each run, aligns every run on the same
rows (intersection of conversation ids for the chosen model), then reports

* ranking metrics per run and model (Kendall tau-b, pairwise and length-weighted
  pairwise accuracy, normalized batch regret), and
* mean / p90 latency of a single non-preemptive server under Poisson arrivals for
  first-come-first-served, each run's predicted-shortest-first order, and the oracle,
  with paired bootstrap intervals for selected method comparisons.

Usage:
    python -m lenrank.evaluate --preds_dir results/preds --model vicuna-13b \
        --runs db_l1 db_listmle db_dist \
        --compare db_dist:db_l1 --out_dir results/eval
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from lenrank.metrics import summarize
from lenrank.sim.simulator import paired_bootstrap_ci, run_experiment

# Display names for figures and tables. Unknown run names are shown as-is.
DISPLAY = {
    "fcfs": "FCFS",
    "oracle": "Oracle",
    "random": "Random",
    "prompt_len_lr": "Prompt length (LR)",
    "tfidf_ridge": "TF-IDF ridge",
    "db_dist": "DistilBERT, 64-bin distribution (mean)",
    "db_l1": "DistilBERT, L1 (SSJF)",
    "db_mse_log": "DistilBERT, MSE (log len)",
    "db_bucket": "DistilBERT, 10 buckets",
    "db_listmle": "DistilBERT, ListMLE",
    "db_pairwise": "DistilBERT, pairwise",
    "db_pairwise_weighted": "DistilBERT, weighted pairwise",
}

# Fixed categorical order (validated palette); FCFS and oracle are neutral references.
PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
REFERENCE_STYLE = {
    "fcfs": dict(color="#52514e", linestyle="--"),
    "oracle": dict(color="#0b0b0b", linestyle=":"),
}


def display(name: str) -> str:
    return DISPLAY.get(name, name)


def load_run(preds_dir: Path, run: str, split: str) -> pd.DataFrame:
    path = preds_dir / run / f"{split}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"missing predictions: {path}")
    df = pd.read_parquet(path, columns=["conversation_id", "model", "resp_len", "score"])
    return df.assign(run=run)


def ranking_table(frames: list[pd.DataFrame]) -> pd.DataFrame:
    """Ranking metrics for every (run, model) pair present in the predictions."""
    rows = []
    for df in frames:
        for model, g in df.groupby("model", sort=True):
            m = summarize(g["resp_len"].to_numpy(), g["score"].to_numpy())
            rows.append({"run": df["run"].iat[0], "model": model, **m})
    return pd.DataFrame(rows)


def align(frames: list[pd.DataFrame], model: str) -> tuple[np.ndarray, dict[str, np.ndarray], int]:
    """Restrict every run to `model` and to the conversation ids all runs share."""
    sub = [f[f["model"] == model].set_index("conversation_id") for f in frames]
    sub = [s for s in sub if len(s)]
    if not sub:
        raise ValueError(f"no predictions for model {model!r}")
    common = sub[0].index
    for s in sub[1:]:
        common = common.intersection(s.index)
    common = common.sort_values()
    lengths = sub[0].loc[common, "resp_len"].to_numpy(np.float64)
    for s in sub[1:]:
        if not np.array_equal(s.loc[common, "resp_len"].to_numpy(np.float64), lengths):
            raise ValueError("runs disagree on resp_len for the same conversation ids")
    scores = {s["run"].iat[0]: s.loc[common, "score"].to_numpy(np.float64) for s in sub}
    return lengths, scores, int(max(len(s) for s in sub))


def summarize_sim(raw: pd.DataFrame) -> pd.DataFrame:
    """Average over seeds and add latency relative to FCFS and to the oracle."""
    metrics = ["mean_latency", "p50_latency", "p90_latency", "p99_latency", "mean_wait", "mean_norm_latency"]
    agg = raw.groupby(["method", "load"], sort=False)[metrics].mean().reset_index()
    ref = agg.set_index(["load", "method"])
    fcfs = ref.xs("fcfs", level="method")["mean_latency"]
    orac = ref.xs("oracle", level="method")["mean_latency"]
    agg["mean_vs_fcfs"] = agg["mean_latency"] / agg["load"].map(fcfs)
    agg["mean_vs_oracle"] = agg["mean_latency"] / agg["load"].map(orac)
    # Share of the FCFS-to-oracle gap a method closes (1 = oracle, 0 = FCFS).
    gap = agg["load"].map(fcfs) - agg["load"].map(orac)
    agg["gap_closed"] = (agg["load"].map(fcfs) - agg["mean_latency"]) / gap
    return agg


def plot_latency(summary: pd.DataFrame, methods: list[str], out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.size": 8, "axes.labelsize": 8, "legend.fontsize": 6.5,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "pdf.fonttype": 42,
    })
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.3), constrained_layout=True)
    learned = [m for m in methods if m not in REFERENCE_STYLE]
    color = {m: PALETTE[i % len(PALETTE)] for i, m in enumerate(learned)}
    for ax, metric, label in [
        (axes[0], "mean_latency", "Mean latency / oracle"),
        (axes[1], "p90_latency", "p90 latency / oracle"),
    ]:
        orac = summary[summary["method"] == "oracle"].set_index("load")[metric]
        for m in ["fcfs", *learned, "oracle"]:
            g = summary[summary["method"] == m].sort_values("load")
            if g.empty:
                continue
            y = g[metric].to_numpy() / g["load"].map(orac).to_numpy()
            style = REFERENCE_STYLE.get(m, dict(color=color.get(m), linestyle="-"))
            ax.plot(g["load"], y, marker="o", markersize=3, linewidth=1.4, label=display(m), **style)
        ax.set_xlabel("Server load $\\rho$")
        ax.set_ylabel(label)
        ax.grid(True, color="#e6e5e1", linewidth=0.6)
        ax.spines[["top", "right"]].set_visible(False)
    axes[1].legend(loc="upper left", frameon=False, ncol=1)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"latency_vs_load.{ext}", dpi=200)
    plt.close(fig)


def latex_table(rank: pd.DataFrame, summary: pd.DataFrame, model: str, load: float, runs: list[str]) -> str:
    """Booktabs rows: tau, weighted pairwise accuracy, mean and p90 latency vs oracle."""
    r = rank[rank["model"] == model].set_index("run")
    s = summary[np.isclose(summary["load"], load)].set_index("method")
    lines = []
    for m in ["fcfs", *runs, "oracle"]:
        tau = f"{r.loc[m, 'kendall_tau_b']:.3f}" if m in r.index else "--"
        wpa = f"{r.loc[m, 'weighted_pairwise_acc']:.3f}" if m in r.index else "--"
        if m == "oracle":
            tau, wpa = "1.000", "1.000"
        mean = f"{s.loc[m, 'mean_vs_oracle']:.2f}" if m in s.index else "--"
        orac90 = s.loc["oracle", "p90_latency"]
        p90 = f"{s.loc[m, 'p90_latency'] / orac90:.2f}" if m in s.index else "--"
        lines.append(f"    {display(m)} & {tau} & {wpa} & {mean} & {p90} \\\\")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--preds_dir", type=Path, default=Path("results/preds"))
    p.add_argument("--runs", nargs="+", required=True, help="run directories under preds_dir")
    p.add_argument("--model", required=True, help="answering LLM whose test set feeds the simulator")
    p.add_argument("--split", default="test")
    p.add_argument("--loads", nargs="+", type=float, default=[0.5, 0.7, 0.8, 0.9, 0.95])
    p.add_argument("--n_requests", type=int, default=20000)
    p.add_argument("--n_seeds", type=int, default=20)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--compare", nargs="*", default=[], help="pairs a:b; reports mean(a) - mean(b) per load")
    p.add_argument("--table_load", type=float, default=0.9)
    p.add_argument("--out_dir", type=Path, default=Path("results/eval"))
    args = p.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    frames = [load_run(args.preds_dir, r, args.split) for r in args.runs]

    rank = ranking_table(frames)
    rank.to_csv(args.out_dir / "ranking_metrics.csv", index=False)

    lengths, scores, n_max = align(frames, args.model)
    if len(lengths) < n_max:
        print(f"[warn] aligned on {len(lengths)} of {n_max} rows (runs cover different rows)")
    scores.pop("oracle", None)  # the simulator adds the oracle itself
    raw = run_experiment(lengths, scores, loads=args.loads, n_requests=args.n_requests,
                         n_seeds=args.n_seeds, seed=args.seed)
    raw.to_csv(args.out_dir / "sim_raw.csv", index=False)
    summary = summarize_sim(raw)
    summary.to_csv(args.out_dir / "sim_summary.csv", index=False)

    comps = []
    for pair in args.compare:
        a, b = pair.split(":")
        if a not in scores or b not in scores:
            print(f"[warn] skipping comparison {pair}: run missing")
            continue
        for load in args.loads:
            for metric in ("mean_latency", "p90_latency"):
                ci = paired_bootstrap_ci(raw, a, b, load=load, metric=metric, seed=args.seed)
                comps.append({"a": a, "b": b, "load": load, "metric": metric, **ci})
    pd.DataFrame(comps).to_csv(args.out_dir / "bootstrap.csv", index=False)

    methods = list(dict.fromkeys(raw["method"]))
    plot_latency(summary, methods, args.out_dir)
    runs_for_table = [r for r in args.runs if r != "oracle"]
    (args.out_dir / "table_rows.tex").write_text(
        latex_table(rank, summary, args.model, args.table_load, runs_for_table))

    meta = {"model": args.model, "split": args.split, "n_rows": int(len(lengths)),
            "mean_resp_len": float(lengths.mean()), "loads": args.loads,
            "n_requests": args.n_requests, "n_seeds": args.n_seeds, "runs": args.runs}
    (args.out_dir / "eval_meta.json").write_text(json.dumps(meta, indent=2))

    show = rank[rank["model"] == args.model][["run", "kendall_tau_b", "weighted_pairwise_acc"]]
    print(show.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    at = summary[np.isclose(summary["load"], args.table_load)]
    print(at[["method", "mean_latency", "p90_latency", "mean_vs_oracle", "gap_closed"]]
          .to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    if comps:
        print(pd.DataFrame(comps).to_string(index=False, float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()
