"""Scheduling experiment: replay the test set through the continuous-batching simulator.

Every test response is one request. A workload is a random order of all test rows with Poisson
arrivals at a rate that gives the requested load rho = rate * mean service / slots, where a
request's service is prefill_cost * prompt tokens + response tokens (time is in decode steps).
Every policy sees the same workload, so differences between policies are paired.

Policies (lower rank runs first; see lenrank.sim.batching):

    fcfs               first come, first served
    l1                 non-preemptive, shortest L1-predicted length first
    mean64             non-preemptive, shortest predicted mean of the 64-bin head first
    l1_preempt         preemptive, L1 prediction minus tokens produced
    gittins            preemptive Gittins index from the 64-bin distribution of `ours`
    gittins_<c>charge  the same with another charge for the recompute a preemption causes
    gittins_<key>      Gittins index from another predictor's distribution
    fair_S<s>          gittins plus the deadline arrival + s / (1 - rho) * predicted p90 service
    tie_tau<t>         Zheng et al. (2026): mean + beta * CVaR with waiting-time decay, time constant t
    ltr_plain          Fu et al. (2024): preemptive by ListMLE score
    ltr_w<w>_q<q>      the same with the starvation counter (promote after w, for q of service)
    oracle_sjf/_srpt   true lengths, non-preemptive and preemptive

A challenger that would preempt is charged for the recompute it causes (lenrank.sim.batching):
"none", "own" (once), "queue" (once per waiting request per slot) or "load" (the queue charge
times 1 / (1 - rho), which also counts the requests that arrive before the queue drains). The
request's "charge" (default "load") is used by l1_preempt, gittins*, fair_* and oracle_srpt;
ltr_* preempts without a charge, as published.

Latency is completion minus arrival, slowdown is latency over the request's own service, and
length deciles are deciles of service. The fairness line is 1 / (1 - rho), the slowdown every
request gets under processor sharing on one server. Requests in the first and last tenth of
each workload are simulated but not measured.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from lenrank import dist as distmod
from lenrank import logt
from lenrank.sim import batching as bt
from lenrank.sim import gittins as gt

REQUEST_KEYS = {"study", "runs", "ours", "seeds", "sim_seeds", "loads", "slots", "prefill_cost", "slack",
                "tie_tau", "ltr"}
OPTIONAL_KEYS = {"sim_seed_start", "charge"}  # first simulation seed (default 0); main charge (default "load")
CHARGE_MODES = ("none", "own", "queue", "load")
CELL = ["rho", "n_slots", "prefill_cost"]
WORKLOAD = ["train_seed", "sim_seed"]
TUNED = ("tie", "ltr")  # families reported at their best setting per cell
BASELINE = "l1"


# --------------------------------------------------------------------------------------
# Request and grid
# --------------------------------------------------------------------------------------
def build_cells(request: dict) -> list[dict]:
    """One cell per (load, slots, prefill cost, training seed, simulation seed)."""
    missing, extra = REQUEST_KEYS - set(request), set(request) - REQUEST_KEYS - OPTIONAL_KEYS
    if missing or extra:
        raise ValueError(f"request keys differ: missing={sorted(missing)}, extra={sorted(extra)}")
    if request["ours"] not in request["runs"]:
        raise ValueError("ours must name one of the runs")
    if not all(0 < r < 1 for r in request["loads"]) or not request["loads"]:
        raise ValueError("loads must lie strictly between 0 and 1")
    if not request["slots"] or any(int(b) != b or b < 1 for b in request["slots"]):
        raise ValueError("slots must be positive integers")
    if not request["prefill_cost"] or any(c < 0 for c in request["prefill_cost"]):
        raise ValueError("prefill_cost must be non-negative")
    if any(s <= 0 for s in request["slack"]) or any(t <= 0 for t in request["tie_tau"]):
        raise ValueError("slack and tie_tau must be positive")
    if any(len(pair) != 2 or min(pair) <= 0 for pair in request["ltr"]):
        raise ValueError("ltr must hold [starve_after, quantum] pairs of positive numbers")
    if request.get("charge", "load") not in CHARGE_MODES:
        raise ValueError(f"charge must be one of {CHARGE_MODES}")
    if int(request["sim_seeds"]) < 1 or not request["seeds"]:
        raise ValueError("need at least one training seed and one simulation seed")
    start = int(request.get("sim_seed_start", 0))
    return [{"rho": float(rho), "n_slots": int(slots), "prefill_cost": float(cost), "train_seed": int(seed),
             "sim_seed": int(sim)}
            for rho in request["loads"] for slots in request["slots"] for cost in request["prefill_cost"]
            for seed in request["seeds"] for sim in range(start, start + int(request["sim_seeds"]))]


# --------------------------------------------------------------------------------------
# Predictions
# --------------------------------------------------------------------------------------
def load_predictors(root: str | Path, runs: dict, seed: int) -> dict:
    """Read each predictor's test predictions for one training seed.

    runs maps a key such as "dist_1x" to a run prefix under `root`; the run directory is
    <prefix>-s<seed>. All runs must be scored on the same test rows in the same order.
    """
    out = {"pred": {}}
    for key, prefix in runs.items():
        run_dir = Path(root) / f"{prefix}-s{seed}"
        frame = pd.read_parquet(run_dir / "test.parquet")
        meta = json.loads((run_dir / "meta.json").read_text())
        if "frame" not in out:
            ids = frame["prompt_hash"] if "prompt_hash" in frame.columns else frame["conversation_id"]
            _, first, prompt = np.unique(ids.to_numpy(), return_index=True, return_inverse=True)
            out.update(frame=frame[["conversation_id", "prompt_len", "resp_len"]].reset_index(drop=True),
                       first=first, prompt=prompt, cap=float(meta["args"]["cap"]))
        elif not (frame["conversation_id"].to_numpy() == out["frame"]["conversation_id"].to_numpy()).all() \
                or not (frame["resp_len"].to_numpy() == out["frame"]["resp_len"].to_numpy()).all():
            raise ValueError(f"{run_dir} is scored on different test rows")
        out["pred"][key] = _predictor(meta["loss"], frame, run_dir, meta, out)
    return out


def _predictor(head: str, frame: pd.DataFrame, run_dir: Path, meta: dict, shared: dict) -> dict:
    cap, first, prompt = shared["cap"], shared["first"], shared["prompt"]
    if head in ("l1", "mse_log"):
        return {"head": "point", "length": np.clip(frame["pred_len"].to_numpy(np.float64), 1.0, cap)}
    if head == "listmle":
        return {"head": "rank", "score": frame["score"].to_numpy(np.float64)}
    edges = distmod.make_log_bins(cap, int(meta["args"]["n_bins"]))  # every head shares the 64-bin grid
    if head == "dist":
        probs = np.load(run_dir / "test_probs.npy")[first].astype(np.float64)
        mean, q90 = frame["pred_mean"].to_numpy(np.float64), frame["pred_q90"].to_numpy(np.float64)
    elif head == "gaussian":
        probs = gt.gaussian_bin_probs(frame["pred_mean"].to_numpy()[first], frame["pred_sigma"].to_numpy()[first], edges)
        mean, q90 = frame["score"].to_numpy(np.float64), frame["pred_q90"].to_numpy(np.float64)
    elif head == "tie":
        mu, sigma = frame["pred_logt_mu"].to_numpy(np.float64)[first], frame["pred_logt_sigma"].to_numpy(np.float64)[first]
        probs = gt.logt_bin_probs(mu, sigma, edges)
        m, cvar = gt.logt_mean_cvar(mu, sigma, cap)
        mean, q90 = m[prompt], logt.quantiles(mu, sigma, [0.9])[:, 0][prompt]
    elif head == "lognormal":
        mu, sigma = (frame[c].to_numpy(np.float64)[first] for c in ("pred_lognormal_mu", "pred_lognormal_sigma"))
        probs = gt.lognormal_bin_probs(mu, sigma, edges)
        mean, q90 = frame["pred_mean"].to_numpy(np.float64), frame["pred_q90"].to_numpy(np.float64)
    else:
        raise ValueError(f"no scheduling use for head {head}")
    out = {"head": head, "table": gt.GittinsTable(gt.merge_overflow(probs), gt.support_points(edges)),
           "mean": np.clip(mean, 1.0, cap), "q90": np.clip(q90, 1.0, cap)}
    if head == "tie":
        out["cvar"] = cvar[prompt]
    return out


# --------------------------------------------------------------------------------------
# Workload, policies, measurement
# --------------------------------------------------------------------------------------
def make_workload(frame: pd.DataFrame, cell: dict) -> dict:
    """Random order of all test rows with Poisson arrivals at the cell's load."""
    n = len(frame)
    rng = np.random.default_rng(cell["sim_seed"])
    rows = rng.permutation(n)
    gaps = rng.exponential(1.0, n)
    length = np.maximum(frame["resp_len"].to_numpy(np.float64)[rows], 1.0)
    prompt = frame["prompt_len"].to_numpy(np.float64)[rows]
    service = cell["prefill_cost"] * prompt + length
    rate = cell["rho"] * cell["n_slots"] / service.mean()
    return {"rows": rows, "arrivals": np.cumsum(gaps) / rate, "length": length, "prompt_len": prompt,
            "service": service}


def _charge(mode: str, rho: float) -> dict:
    return {"charge": "queue" if mode == "load" else mode, "charge_scale": 1.0 / (1.0 - rho) if mode == "load" else 1.0}


def build_policies(preds: dict, work: dict, cell: dict, request: dict) -> dict:
    rows, arr, prompt = work["rows"], work["arrivals"], preds["prompt"][work["rows"]]
    prefill = cell["prefill_cost"] * work["prompt_len"]
    main = request.get("charge", "load")
    charge = _charge(main, cell["rho"])
    out = {"fcfs": bt.Static(arr), "oracle_sjf": bt.Static(work["service"]),
           "oracle_srpt": bt.Remaining(work["length"], **charge)}
    for key, p in preds["pred"].items():
        if p["head"] == "point":
            out["l1"] = bt.Static(p["length"][rows] + prefill)
            out["l1_preempt"] = bt.Remaining(p["length"][rows], **charge)
        elif p["head"] == "rank":
            score = p["score"][rows]
            out["ltr_plain"] = bt.Static(score, preemptive=True)
            for starve, quantum in request["ltr"]:
                out[f"ltr_w{starve:g}_q{quantum:g}"] = bt.StarvationGuard(bt.Static(score, preemptive=True), starve, quantum)
        elif key == request["ours"]:
            out["mean64"] = bt.Static(p["mean"][rows] + prefill)
            out["gittins"] = bt.Gittins(p["table"], prompt, **charge)
            for mode in CHARGE_MODES:
                if mode != main:
                    name = "gittins_nocharge" if mode == "none" else f"gittins_{mode}charge"
                    out[name] = bt.Gittins(p["table"], prompt, **_charge(mode, cell["rho"]))
            q90 = p["q90"][rows]
            for slack in request["slack"]:
                deadline = arr + slack / (1.0 - cell["rho"]) * (prefill + q90)
                out[f"fair_S{slack:g}"] = bt.Deadline(bt.Gittins(p["table"], prompt, **charge), deadline, q90)
        else:
            out[f"gittins_{key}"] = bt.Gittins(p["table"], prompt, **charge)
        if p["head"] == "tie":
            for tau in request["tie_tau"]:
                out[f"tie_tau{tau:g}"] = bt.TieScore(p["mean"][rows], p["cvar"][rows], arr, tau=tau)
    return out


def measure(work: dict, res: bt.SimResult, line: float) -> dict:
    n = len(work["arrivals"])
    keep = slice(n // 10, n - n // 10)
    service = work["service"][keep]
    latency = (res.completion - work["arrivals"])[keep]
    slowdown = latency / service
    decile = np.searchsorted(np.quantile(work["service"], np.arange(1, 10) / 10), service, side="right")
    out = {"mean_latency": latency.mean(), "p50_latency": np.quantile(latency, 0.5),
           "p90_latency": np.quantile(latency, 0.9), "p99_latency": np.quantile(latency, 0.99),
           "mean_slowdown": slowdown.mean(), "p90_slowdown": np.quantile(slowdown, 0.9),
           "p99_slowdown": np.quantile(slowdown, 0.99), "share_over_line": (slowdown > line).mean(),
           "preemptions_per_request": res.preemptions[keep].mean(),
           "recompute_share": res.recompute_time / res.busy_time}
    for d in range(10):
        out[f"slow_d{d}"] = slowdown[decile == d].mean()
        out[f"lat_d{d}"] = latency[decile == d].mean()
    return {k: float(v) for k, v in out.items()}


def run_cell(preds: dict, cell: dict, request: dict) -> list[dict]:
    """Simulate every policy on one workload; one result row per policy."""
    work = make_workload(preds["frame"], cell)
    rows = []
    for name, policy in build_policies(preds, work, cell, request).items():
        res = bt.simulate(work["arrivals"], work["length"], policy, n_slots=cell["n_slots"],
                          prompt_len=work["prompt_len"], prefill_cost=cell["prefill_cost"])
        rows.append({**cell, "policy": name, **measure(work, res, 1.0 / (1.0 - cell["rho"]))})
    return rows


# --------------------------------------------------------------------------------------
# Analysis
# --------------------------------------------------------------------------------------
def _tuned(rows: pd.DataFrame) -> pd.DataFrame:
    """Replace each tuned family by its best setting (lowest mean latency) in every cell."""
    family = rows["policy"].str.extract(r"^(%s)_" % "|".join(TUNED))[0]
    keep = [rows[family.isna()].assign(setting="")]
    for name in TUNED:
        sub = rows[family == name]
        if sub.empty:
            continue
        mean = sub.groupby(CELL + ["policy"])["mean_latency"].mean().reset_index()
        best = mean.loc[mean.groupby(CELL)["mean_latency"].idxmin(), CELL + ["policy"]]
        chosen = sub.merge(best, on=CELL + ["policy"])
        keep.append(chosen.assign(setting=chosen["policy"], policy=name))
    return pd.concat(keep, ignore_index=True)


def analyze(rows: pd.DataFrame, out_dir: str | Path, n_boot: int = 10_000, seed: int = 0) -> dict:
    """Write rows.csv (raw), summary.csv / summary.md (cell means) and paired.csv (vs L1 ordering)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows.to_csv(out_dir / "rows.csv", index=False)
    tuned = _tuned(rows)
    metrics = [c for c in rows.columns if c not in CELL + WORKLOAD + ["policy"]]
    group = tuned.groupby(CELL + ["policy"])
    summary = group[metrics].mean()
    summary["latency_sd"] = group["mean_latency"].std()
    summary["n_workloads"] = group.size()
    summary["setting"] = group["setting"].first()
    summary = summary.reset_index()
    summary["line"] = 1.0 / (1.0 - summary["rho"])
    summary["worst_decile_slowdown"] = summary[[f"slow_d{d}" for d in range(10)]].max(axis=1)
    summary["under_line"] = summary["worst_decile_slowdown"] <= summary["line"]

    rng = np.random.default_rng(seed)
    paired = []
    for cell, sub in tuned.groupby(CELL):
        wide = sub.pivot_table(index=WORKLOAD, columns="policy", values="mean_latency")
        if BASELINE not in wide.columns:
            continue
        draw = rng.integers(0, len(wide), size=(n_boot, len(wide)))
        base = wide[BASELINE].to_numpy()
        for policy in wide.columns.drop(BASELINE):
            mine = wide[policy].to_numpy()
            diff, ratio = (mine - base)[draw].mean(axis=1), mine[draw].mean(axis=1) / base[draw].mean(axis=1) - 1.0
            paired.append({**dict(zip(CELL, cell)), "policy": policy, "diff": float((mine - base).mean()),
                           "lo": float(np.quantile(diff, 0.025)), "hi": float(np.quantile(diff, 0.975)),
                           "change": float(mine.mean() / base.mean() - 1.0),
                           "change_lo": float(np.quantile(ratio, 0.025)), "change_hi": float(np.quantile(ratio, 0.975))})
    paired = pd.DataFrame(paired)
    summary.to_csv(out_dir / "summary.csv", index=False)
    paired.to_csv(out_dir / "paired.csv", index=False)
    (out_dir / "summary.md").write_text(_markdown(summary, paired))
    return {"summary": summary, "paired": paired}


def _markdown(summary: pd.DataFrame, paired: pd.DataFrame) -> str:
    lines = ["# Scheduling experiment", "",
             "Latency in decode steps, mean over workloads. Change is mean latency against L1 ordering on the same "
             "workloads, with a 95% bootstrap interval. Worst decile is the largest mean slowdown of any length "
             "decile; the line is 1 / (1 - load)."]
    change = {} if paired.empty else paired.set_index(CELL + ["policy"])
    for cell, sub in summary.groupby(CELL):
        lines += ["", "## load %.2f, %d slots, prefill cost %g (line %.1f)" % (*cell, 1.0 / (1.0 - cell[0])), "",
                  "| policy | mean latency | p90 latency | change vs L1 | mean slowdown | worst decile | preemptions |",
                  "|---|---|---|---|---|---|---|"]
        for r in sub.sort_values("mean_latency").itertuples():
            key = (*cell, r.policy)
            vs = "" if len(change) == 0 or key not in change.index else "%+.1f%% [%+.1f, %+.1f]" % tuple(
                100 * change.loc[key, c] for c in ("change", "change_lo", "change_hi"))
            name = r.policy + (" (%s)" % r.setting if r.setting else "")
            lines.append("| %s | %.0f | %.0f | %s | %.2f | %.2f | %.2f |" % (
                name, r.mean_latency, r.p90_latency, vs, r.mean_slowdown, r.worst_decile_slowdown,
                r.preemptions_per_request))
    return "\n".join(lines) + "\n"
