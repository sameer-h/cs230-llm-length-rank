"""Compare the equal-budget training arms (1x / 4x / 20x) across heads and seeds.

Reads the runs of one or more studies, <runs_dir>/<head>-<arm>-s<seed>/ (e.g. dist-4x-s1), each
written by lenrank.train --select_best val_crps, and scores them on the shared test set
(1,000 prompts x 20 answers). Outputs in <out_dir>:

    per_run.csv       one row per run: the lenrank.eval_dist metrics plus tail metrics and the
                      epoch that validation selected
    summary.csv/.md   mean and standard deviation over seeds for every (head, arm)
    pairwise.csv      paired differences between arms (same head) and between heads (same arm)
                      with bootstrap confidence intervals
    val_history.csv   validation CRPS after every epoch of every run
    study_meta.json   what was compared and how

Tail metrics. The scheduler uses upper quantiles, so besides CRPS we report the pinball
(quantile) loss of the predicted median, 90th and 95th percentile (Koenker and Bassett,
"Regression Quantiles", Econometrica 1978), and the share of answers at or below the predicted
90th / 95th percentile, which a calibrated model puts at 0.90 / 0.95. Predicted quantiles are
clipped to [1, cap] and capped answers count as the cap, the convention CRPS uses here; a
capped answer is "at or below" a quantile only when that quantile reaches the cap. A point
forecast (L1) uses its one prediction for every quantile. The TIE baseline (head "tie",
lenrank.logt) predicts a log-t distribution and is scored like the other distributions.

Paired bootstrap. Every run is scored on the same test prompts, so two settings are compared
on per-prompt mean scores. Each replicate resamples the test prompts (shared by both sides)
and, independently for each side, its seeds, both with replacement (Efron and Tibshirani, "An
Introduction to the Bootstrap", 1993, ch. 16 for the paired case). The interval is the
2.5% to 97.5% range of the replicated differences. With three seeds the seed component is
rough and somewhat too small; the per-seed numbers in per_run.csv show the seed spread itself.

CLI:
    python -m lenrank.arms_study --runs_dir results/arm_runs/study --out_dir results/arm_study
"""
from __future__ import annotations

import argparse
import itertools
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from lenrank import dist as D
from lenrank import eval_dist as E
from lenrank import gaussian as G
from lenrank import logt as T

RUN_ID = re.compile(r"^(?P<head>[a-z0-9_]+)-(?P<arm>\d+x)-s(?P<seed>\d+)$")
QUANTILE_LEVELS = (0.5, 0.9, 0.95)
PROMPT_METRICS = ("crps", "pinball_50", "pinball_90", "pinball_95")
SUMMARY_METRICS = ("crps", "pinball_50", "pinball_90", "pinball_95", "coverage_90", "coverage_50",
                   "below_q90", "below_q95", "kendall_tau_b", "mae", "selected_epoch")
HEAD_ORDER = ("dist", "gaussian", "tie", "l1")


def run_id(head: str, arm: str, seed: int) -> str:
    """arm is 'arm_4x' or '4x'."""
    return f"{head}-{arm.removeprefix('arm_')}-s{int(seed)}"


def parse_run_id(name: str) -> dict | None:
    m = RUN_ID.match(name)
    return {"head": m["head"], "arm": m["arm"], "seed": int(m["seed"])} if m else None


def arm_key(arm: str) -> int:
    return int(arm.removesuffix("x"))


def pinball(y, q_pred, level: float) -> np.ndarray:
    """Per-row pinball loss of the predicted level quantile: max(level * d, (level - 1) * d), d = y - q."""
    d = np.asarray(y, dtype=np.float64) - np.asarray(q_pred, dtype=np.float64)
    return np.maximum(level * d, (level - 1.0) * d)


def quantile_predictions(r: dict, cap: float, levels=QUANTILE_LEVELS) -> np.ndarray:
    """Predicted quantiles [N, len(levels)] of a loaded run (see lenrank.eval_dist.load_run), in [1, cap]."""
    df, kind = r["df"], r["kind"]
    levels = list(levels)
    if kind == "dist":
        q = D.quantiles(r["probs"], r["edges"], levels)
    elif kind == "gaussian":
        q = G.quantiles(df["pred_mean"].to_numpy(np.float64), df["pred_sigma"].to_numpy(np.float64), levels)
    elif kind == "logt":
        q = T.quantiles(df["pred_logt_mu"].to_numpy(np.float64), df["pred_logt_sigma"].to_numpy(np.float64), levels)
    elif kind == "point":
        q = np.repeat(df["pred_len"].to_numpy(np.float64)[:, None], len(levels), axis=1)
    else:
        raise ValueError(f"run {r['run']} has no length predictions (kind {kind})")
    return np.clip(q, 1.0, float(cap))


def per_row_crps(r: dict, cap: float) -> np.ndarray:
    df, kind = r["df"], r["kind"]
    y = df["resp_len"].to_numpy(np.float64)
    cens = D.censored_flags(y, cap, df["censored"].to_numpy() if "censored" in df.columns else None)
    if kind == "dist":
        return D.crps(r["probs"], y, r["edges"], cap, cens, reduction="none")
    if kind == "gaussian":
        return G.crps(df["pred_mean"].to_numpy(np.float64), df["pred_sigma"].to_numpy(np.float64), y, cap, cens)
    if kind == "logt":
        return T.crps(df["pred_logt_mu"].to_numpy(np.float64), df["pred_logt_sigma"].to_numpy(np.float64), y, cap, cens)
    if kind == "point":
        return D.crps(df["pred_len"].to_numpy(np.float64), y, None, cap, cens, reduction="none")
    raise ValueError(f"run {r['run']} has no length predictions (kind {kind})")


def score_run(r: dict, cap: float) -> tuple[dict, pd.DataFrame]:
    """Metrics row of one run and its per-prompt mean scores (index: prompt_hash, sorted)."""
    df = r["df"]
    if "prompt_hash" not in df.columns:
        raise ValueError(f"run {r['run']} has no prompt_hash column")
    row, _ = E.evaluate_run(r, cap, E.DEFAULT_LEVELS)
    y = df["resp_len"].to_numpy(np.float64)
    cens = D.censored_flags(y, cap, df["censored"].to_numpy() if "censored" in df.columns else None)
    y_eff = np.where(cens, cap, np.clip(y, 1.0, cap))
    q = quantile_predictions(r, cap)
    rows = pd.DataFrame({"prompt_hash": df["prompt_hash"].to_numpy(), "crps": per_row_crps(r, cap)})
    for j, level in enumerate(QUANTILE_LEVELS):
        name = f"pinball_{round(100 * level):d}"
        rows[name] = pinball(y_eff, q[:, j], level)
        row[name] = float(rows[name].mean())
        if level > 0.5:
            below = np.where(cens, q[:, j] >= cap, y_eff <= q[:, j])
            row[f"below_q{round(100 * level):d}"] = float(below.mean()) if r["kind"] != "point" else float("nan")
    return row, rows.groupby("prompt_hash", sort=True)[list(PROMPT_METRICS)].mean()


def paired_bootstrap(a, b, n_boot: int = 10_000, seed: int = 0, chunk: int = 500) -> dict:
    """Difference mean(a) - mean(b) of per-prompt scores with a bootstrap interval.

    a: [S_a, P] and b: [S_b, P], one row per seed and one column per test prompt (the same
    prompts in the same order on both sides). Each replicate draws P prompts, used for both
    sides, and S_a / S_b seeds, all with replacement.
    """
    a, b = np.atleast_2d(np.asarray(a, np.float64)), np.atleast_2d(np.asarray(b, np.float64))
    if a.shape[1] != b.shape[1]:
        raise ValueError("both sides need the same prompts")
    n_prompts = a.shape[1]
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot)
    for start in range(0, n_boot, chunk):
        n = min(chunk, n_boot - start)
        wa = rng.multinomial(a.shape[0], np.full(a.shape[0], 1.0 / a.shape[0]), size=n) / a.shape[0]
        wb = rng.multinomial(b.shape[0], np.full(b.shape[0], 1.0 / b.shape[0]), size=n) / b.shape[0]
        counts = rng.multinomial(n_prompts, np.full(n_prompts, 1.0 / n_prompts), size=n) / n_prompts
        diffs[start:start + n] = ((wa @ a - wb @ b) * counts).sum(axis=1)
    lo, hi = np.quantile(diffs, [0.025, 0.975])
    return {"mean_a": float(a.mean()), "mean_b": float(b.mean()), "diff": float(a.mean() - b.mean()),
            "ci_lo": float(lo), "ci_hi": float(hi),
            "p_two_sided": float(min(1.0, 2 * min((diffs <= 0).mean(), (diffs >= 0).mean()))),
            "n_seeds_a": int(a.shape[0]), "n_seeds_b": int(b.shape[0]), "n_prompts": int(n_prompts)}


def _selection(meta: dict) -> dict:
    sel = meta.get("selection") or {}
    return {"selected_epoch": sel.get("selected_epoch"), "epochs_run": sel.get("epochs_run"),
            "val_crps_selected": sel.get("val_crps")}


def _val_history(run_dir: Path, info: dict) -> pd.DataFrame | None:
    path, meta_path = run_dir / "val_history.csv", run_dir / "meta.json"
    if not path.exists() or not meta_path.exists():
        return None
    hist = pd.read_csv(path)
    steps = json.loads(meta_path.read_text()).get("steps_per_epoch")
    hist.insert(0, "epoch", hist["step"] / steps if steps else np.nan)
    for k in ("seed", "arm", "head"):
        hist.insert(0, k, info[k])
    return hist


def _fmt(mean: float, sd: float, digits: int) -> str:
    if not np.isfinite(mean):
        return "--"
    return f"{mean:.{digits}f}" + (f" ± {sd:.{digits}f}" if np.isfinite(sd) else "")


def summary_markdown(summary: pd.DataFrame) -> str:
    cols = [("crps", "CRPS", 1, 1.0), ("pinball_90", "pinball p90", 1, 1.0), ("pinball_95", "pinball p95", 1, 1.0),
            ("coverage_90", "90% cov. (%)", 1, 100.0), ("coverage_50", "50% cov. (%)", 1, 100.0),
            ("below_q90", "at or below p90 (%)", 1, 100.0), ("kendall_tau_b", "Kendall tau_b", 3, 1.0),
            ("selected_epoch", "epoch", 1, 1.0)]
    lines = ["| head | arm | seeds | " + " | ".join(c[1] for c in cols) + " |",
             "| --- | --- | --- | " + " | ".join("---" for _ in cols) + " |"]
    for _, s in summary.iterrows():
        cells = [_fmt(scale * s[f"{k}_mean"], scale * s[f"{k}_sd"], d) for k, _, d, scale in cols]
        lines.append(f"| {s['head']} | {s['arm']} | {int(s['n_seeds'])} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def analyze(runs_dir, out_dir: str | Path, cap: float = 2048, n_boot: int = 10_000, seed: int = 0) -> dict:
    """runs_dir: one directory of runs or several (run names must then be unique across them)."""
    dirs = [Path(runs_dir)] if isinstance(runs_dir, (str, Path)) else [Path(d) for d in runs_dir]
    out = Path(out_dir)
    where = {}
    for d in dirs:
        for p in sorted(d.iterdir()):
            if p.is_dir() and parse_run_id(p.name) and (p / "test.parquet").exists():
                if p.name in where:
                    raise ValueError(f"run {p.name} exists in both {where[p.name]} and {d}")
                where[p.name] = d
    found = sorted((name, parse_run_id(name)) for name in where)
    if not found:
        raise SystemExit(f"[arms_study] no finished runs under {', '.join(map(str, dirs))}")
    out.mkdir(parents=True, exist_ok=True)

    per_run, prompts, histories, reference = [], {}, [], None
    for name, info in found:
        r = E.load_run(where[name], name, "test", None, None, cap)
        ids = r["df"]["conversation_id"].to_numpy()
        if reference is None:
            reference = ids
        elif not np.array_equal(reference, ids):
            raise ValueError(f"run {name} was scored on different test rows than {found[0][0]}")
        row, table = score_run(r, cap)
        per_run.append({**info, **_selection(r["meta"]), **row})
        prompts[name] = table
        hist = _val_history(where[name] / name, info)
        if hist is not None:
            histories.append(hist)
        print(f"[arms_study] {name}: CRPS {row['crps']:.2f}, tau {row['kendall_tau_b']:.3f}", flush=True)
    index = next(iter(prompts.values())).index
    if any(not t.index.equals(index) for t in prompts.values()):
        raise ValueError("runs cover different test prompts")

    per_run = pd.DataFrame(per_run)
    head_rank = {h: i for i, h in enumerate(HEAD_ORDER)}
    per_run["_h"] = per_run["head"].map(lambda h: head_rank.get(h, len(head_rank)))
    per_run["_a"] = per_run["arm"].map(arm_key)
    per_run = per_run.sort_values(["_h", "head", "_a", "seed"]).drop(columns=["_h", "_a"]).reset_index(drop=True)
    per_run.to_csv(out / "per_run.csv", index=False)

    groups = []
    for (head, arm), g in per_run.groupby(["head", "arm"], sort=False):
        row = {"head": head, "arm": arm, "n_seeds": len(g), "seeds": " ".join(map(str, g["seed"]))}
        for k in SUMMARY_METRICS:
            v = pd.to_numeric(g[k], errors="coerce").to_numpy(np.float64)
            row[f"{k}_mean"] = float(np.nanmean(v)) if np.isfinite(v).any() else float("nan")
            row[f"{k}_sd"] = float(np.nanstd(v, ddof=1)) if np.isfinite(v).sum() > 1 else float("nan")
        groups.append(row)
    summary = pd.DataFrame(groups)
    summary.to_csv(out / "summary.csv", index=False)
    (out / "summary.md").write_text(summary_markdown(summary))

    def stack(head: str, arm: str, metric: str) -> np.ndarray:
        names = [n for n, i in found if i["head"] == head and i["arm"] == arm]
        return np.stack([prompts[n][metric].to_numpy() for n in names])

    heads = list(dict.fromkeys(per_run["head"]))
    arms = sorted(set(per_run["arm"]), key=arm_key)
    have = set(zip(per_run["head"], per_run["arm"]))
    pairs = []
    for metric in ("crps", "pinball_90", "pinball_95"):
        for head in heads:
            for arm_a, arm_b in itertools.combinations(arms, 2):
                if (head, arm_a) in have and (head, arm_b) in have:
                    res = paired_bootstrap(stack(head, arm_a, metric), stack(head, arm_b, metric), n_boot, seed)
                    pairs.append({"comparison": "arms", "within": head, "a": arm_a, "b": arm_b, "metric": metric, **res})
        for arm in arms:
            for head_a, head_b in itertools.combinations(heads, 2):
                if (head_a, arm) in have and (head_b, arm) in have:
                    res = paired_bootstrap(stack(head_a, arm, metric), stack(head_b, arm, metric), n_boot, seed)
                    pairs.append({"comparison": "heads", "within": arm, "a": head_a, "b": head_b, "metric": metric, **res})
    pairwise = pd.DataFrame(pairs)
    pairwise.to_csv(out / "pairwise.csv", index=False)

    if histories:
        pd.concat(histories, ignore_index=True).to_csv(out / "val_history.csv", index=False)
    meta = {"runs_dirs": [str(d) for d in dirs], "runs": [n for n, _ in found], "split": "test", "cap": cap,
            "n_test_rows": int(len(reference)), "n_test_prompts": int(len(index)), "n_boot": n_boot, "bootstrap_seed": seed,
            "difference": "a minus b; negative means a has the lower (better) loss",
            "bootstrap": "test prompts resampled jointly for both sides, seeds resampled within each side",
            "quantile_levels": list(QUANTILE_LEVELS)}
    (out / "study_meta.json").write_text(json.dumps(meta, indent=2))
    print(summary_markdown(summary))
    print(f"[arms_study] wrote {out}")
    return {"per_run": per_run, "summary": summary, "pairwise": pairwise}


def diagnostics(runs_dir, arms_dir: str | Path, out_dir: str | Path, cap: float = 2048, n_bins: int = 64) -> dict:
    """Tables behind the diagnostic figures (scripts/figures/run_diagnostics.py).

    train_loss.csv: mean logged training loss of every run in each epoch (each head in its own
    units). lengths.csv: how many responses of each training arm, of validation and of test fall
    in each of the n_bins log-spaced length bins. length_stats.csv: size and quantiles of the same
    splits. Validation and test are read from the first arm (they are the same in every arm).
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    loss = []
    for d in [Path(x) for x in ([runs_dir] if isinstance(runs_dir, (str, Path)) else runs_dir)]:
        for p in sorted(d.iterdir()):
            info = parse_run_id(p.name)
            if not (p.is_dir() and info and (p / "train_log.csv").exists()):
                continue
            log = pd.read_csv(p / "train_log.csv")
            by_epoch = log.groupby(np.ceil(log["epoch"] - 1e-9).clip(lower=1).astype(int))["loss"]
            loss.append(pd.DataFrame({**info, "epoch": by_epoch.mean().index, "train_loss": by_epoch.mean().to_numpy(),
                                      "n_logged": by_epoch.size().to_numpy()}))
    arms = sorted((p for p in Path(arms_dir).iterdir() if p.is_dir() and (p / "train.parquet").exists()),
                  key=lambda p: arm_key(p.name.removeprefix("arm_")))
    splits = {f"train_{p.name.removeprefix('arm_')}": p / "train.parquet" for p in arms}
    splits.update(val=arms[0] / "val.parquet", test=arms[0] / "test.parquet")
    edges = D.make_log_bins(cap, n_bins)
    hist, stats = [], []
    for name, path in splits.items():
        frame = pd.read_parquet(path)
        y = frame["resp_len"].to_numpy(np.float64)
        prompts = frame["prompt_hash" if "prompt_hash" in frame.columns else "conversation_id"].nunique()
        hist.append(pd.DataFrame({"split": name, "bin": np.arange(n_bins), "lower_edge": edges,
                                  "count": np.bincount(D.bin_index(y, edges), minlength=n_bins)}))
        stats.append({"split": name, "n": len(y), "n_prompts": prompts, "responses_per_prompt": len(y) / prompts,
                      "mean": y.mean(), "median": np.median(y), "p10": np.quantile(y, 0.1), "p90": np.quantile(y, 0.9),
                      "p99": np.quantile(y, 0.99), "capped_share": float((y >= cap).mean()),
                      "prompt_len_median": float(frame["prompt_len"].median())})
    tables = {"train_loss": pd.concat(loss, ignore_index=True), "lengths": pd.concat(hist, ignore_index=True),
              "length_stats": pd.DataFrame(stats)}
    for name, table in tables.items():
        table.to_csv(out_dir / f"{name}.csv", index=False)
    return tables


def main(argv: list[str] | None = None) -> dict:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs_dir", type=Path, nargs="+", required=True)
    p.add_argument("--out_dir", type=Path, required=True)
    p.add_argument("--cap", type=float, default=2048)
    p.add_argument("--n_boot", type=int, default=10_000)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)
    return analyze(args.runs_dir, args.out_dir, args.cap, args.n_boot, args.seed)


if __name__ == "__main__":
    main()
