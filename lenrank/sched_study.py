"""Standalone scheduling of saved predictions; never trains or launches remote jobs.

Run ``python -m lenrank.sched_study --help``. Each invocation writes a NEW directory.
``--models`` selects run keys; ``--policies`` selects policy families (default:
Gittins only). References and L1 must be explicitly selected. ``--combine`` accepts
only outputs from this command with matching workload/implementation provenance,
not the partner's policy-less cell cache. Raw rows remain available in rows.csv.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import scipy

from lenrank import dist as distmod
from lenrank import logt
from lenrank.sim import batching as bt
from lenrank.sim import gittins as gt

CHARGE_MODES = ("none", "own", "queue", "load")
REFERENCES = ("fcfs", "oracle_sjf", "oracle_srpt")
POLICIES = (*REFERENCES, "gittins", "mean", "fair", "l1", "l1_preempt", "ltr", "tie",
            "gittins_nocharge", "gittins_owncharge", "gittins_queuecharge", "gittins_loadcharge")
CELL = ["rho", "n_slots", "prefill_cost"]
WORKLOAD = ["train_seed", "sim_seed"]
ROW_KEY = CELL + WORKLOAD + ["policy"]
DEFAULTS = {
    "seeds": [0, 1, 2], "sim_seeds": 5, "sim_seed_start": 100,
    "loads": [0.5, 0.7, 0.8, 0.9, 0.95], "slots": [1, 8], "prefill_cost": [0.015],
    "charge": "queue", "slack": [1, 2, 4, 8], "tie_tau": [1200, 4800, 19200, 76800],
    "ltr": [[4000, 500], [16000, 500], [16000, 2000], [64000, 2000]],
}
SCHEMA = 1


def effective_request(request: dict) -> dict:
    extra = set(request) - set(DEFAULTS) - {"study", "runs", "models", "policies"}
    if extra or not isinstance(request.get("runs"), dict) or not request["runs"]:
        raise ValueError(f"request requires nonempty runs mapping; unknown keys: {sorted(extra)}")
    out = {**DEFAULTS, **request}
    for key in ("seeds", "slots"):
        values = out[key]
        if not values or any(isinstance(v, bool) or int(v) != v or v < (1 if key == "slots" else 0)
                             for v in values) or len(set(values)) != len(values):
            raise ValueError(f"{key} must contain distinct {'positive' if key == 'slots' else 'nonnegative'} integers")
        out[key] = [int(v) for v in values]
    for key, lower, upper in (("loads", 0, 1), ("prefill_cost", 0, np.inf),
                              ("slack", 0, np.inf), ("tie_tau", 0, np.inf)):
        values = out[key]
        if not values or any(not np.isfinite(v) or v >= upper
                             or (v < lower if key == "prefill_cost" else v <= lower) for v in values) \
                or len(set(values)) != len(values):
            raise ValueError(f"invalid {key}: need distinct finite values in ({lower}, {upper})")
        out[key] = [float(v) for v in values]
    for key, lower in (("sim_seed_start", 0), ("sim_seeds", 1)):
        value = out[key]
        if isinstance(value, bool) or int(value) != value or value < lower:
            raise ValueError(f"{key} must be an integer >= {lower}")
        out[key] = int(value)
    if out["charge"] not in CHARGE_MODES:
        raise ValueError(f"charge must be one of {CHARGE_MODES}")
    if not out["ltr"] or any(len(p) != 2 or any(not np.isfinite(v) or v <= 0 for v in p) for p in out["ltr"]):
        raise ValueError("ltr must contain positive finite [starve_after, quantum] pairs")
    out["ltr"] = [[float(v) for v in p] for p in out["ltr"]]
    if len({tuple(p) for p in out["ltr"]}) != len(out["ltr"]):
        raise ValueError("duplicate ltr settings")
    for key, prefix in out["runs"].items():
        if not isinstance(key, str) or not key or not isinstance(prefix, str) or not prefix:
            raise ValueError("runs must map nonempty model keys to run-directory prefixes")
    return out


def build_cells(request: dict) -> list[dict]:
    """The partner's load/slots/prefill/training-seed/simulation-seed grid."""
    r = effective_request(request)
    return [{"rho": float(rho), "n_slots": int(slots), "prefill_cost": float(cost),
             "train_seed": int(seed), "sim_seed": int(sim)}
            for rho in r["loads"] for slots in r["slots"] for cost in r["prefill_cost"]
            for seed in r["seeds"] for sim in range(r["sim_seed_start"], r["sim_seed_start"] + r["sim_seeds"])]


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json_hash(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _implementation() -> dict:
    return {"sources": {name: _sha(Path(module.__file__)) for name, module in
                        (("batching", bt), ("gittins", gt), ("dist", distmod), ("logt", logt))}
            | {"sched_study": _sha(Path(__file__))},
            "numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__}


def _common(request: dict) -> dict:
    return {"schema": SCHEMA, "settings": {key: request[key] for key in DEFAULTS},
            "implementation": _implementation(),
            "conventions": {"arrival": "default_rng-permutation-then-exponential-v1",
                            "measurement": "trim-arrival-order-10pct-each-end;deciles-all-service-v1",
                            "recompute": "prefill_cost*(prompt_len+decoded_age)",
                            "gittins": "upper-bin-support;merge-overflow;floor=1e-9"}}


def _identity(frame: pd.DataFrame, cap: float) -> tuple[dict, np.ndarray, np.ndarray]:
    required = ["conversation_id", "prompt_len", "resp_len"]
    if frame.empty or any(c not in frame for c in required):
        raise ValueError(f"test predictions must contain nonempty {required}")
    columns = required + [c for c in ("prompt_hash", "model", "censored") if c in frame]
    if frame[columns].isna().any().any():
        raise ValueError("test row identity, labels and grouping must not contain missing values")
    for c in ("prompt_len", "resp_len"):
        values = frame[c].to_numpy(np.float64)
        if not np.isfinite(values).all() or (values < 0).any():
            raise ValueError(f"{c} must be finite and nonnegative")
    ids = frame["prompt_hash"] if "prompt_hash" in frame else frame["conversation_id"]
    _, first, prompt = np.unique(ids.to_numpy(), return_index=True, return_inverse=True)
    payload = {"columns": columns, "rows": frame[columns].to_dict(orient="list")}
    return {"rows_sha256": _json_hash(payload), "n_rows": len(frame),
            "grouping": "prompt_hash" if "prompt_hash" in frame else "conversation_id", "cap": cap}, first, prompt


def load_predictors(root: str | Path, runs: dict, seed: int, *, adapt: bool = True) -> dict:
    """Load ONLY selected runs and require identical ordered test rows and caps."""
    out = {"pred": {}, "sources": {}}
    for key, prefix in runs.items():
        run_dir = (Path(root) / f"{prefix}-s{seed}").resolve()
        frame = pd.read_parquet(run_dir / "test.parquet").reset_index(drop=True)
        meta = json.loads((run_dir / "meta.json").read_text())
        args = meta.get("args", {})
        cap = float(meta.get("cap", args.get("cap", float("nan"))))
        if not np.isfinite(cap) or cap <= 1 or ("cap" in args and float(args["cap"]) != cap):
            raise ValueError(f"{run_dir}: missing, invalid or conflicting cap metadata")
        for declared in (meta.get("seed"), args.get("seed")):
            if declared is not None and declared != seed:
                raise ValueError(f"{run_dir}: training seed differs from requested seed {seed}")
        identity, first, prompt = _identity(frame, cap)
        if "identity" in out and identity != out["identity"]:
            raise ValueError(f"{run_dir}: different test rows/labels/prompt_len/grouping or cap")
        if "identity" not in out:
            out.update(frame=frame, identity=identity, first=first, prompt=prompt, cap=cap)
        files = ["meta.json", "test.parquet"] + (["test_probs.npy"] if meta["loss"] == "dist" and adapt else [])
        out["sources"][key] = {"prefix": prefix, "directory": str(run_dir), "head": meta["loss"],
                               "files": {name: _sha(run_dir / name) for name in files}}
        if adapt:
            out["pred"][key] = _predictor(meta["loss"], frame, run_dir, meta, out)
    return out


def _column(frame, name):
    values = frame[name].to_numpy(np.float64)
    if not np.isfinite(values).all():
        raise ValueError(f"nonfinite prediction column: {name}")
    return values


def _predictor(head: str, frame: pd.DataFrame, run_dir: Path, meta: dict, shared: dict) -> dict:
    cap, first, prompt = shared["cap"], shared["first"], shared["prompt"]
    if head in ("l1", "mse_log"):
        return {"head": "point", "length": np.clip(_column(frame, "pred_len"), 1.0, cap)}
    if head == "listmle":
        return {"head": "rank", "score": _column(frame, "score")}
    n_bins = meta.get("n_bins") or meta.get("args", {}).get("n_bins") or 64
    edges = distmod.make_log_bins(cap, int(n_bins))
    if head == "dist":
        probs = np.load(run_dir / "test_probs.npy", allow_pickle=False)
        if probs.shape != (len(frame), len(edges)) or not np.isfinite(probs).all() \
                or (probs < 0).any() or (probs.sum(axis=1) <= 0).any():
            raise ValueError(f"{run_dir}: invalid test_probs.npy")
        probs = probs[first].astype(np.float64)
        mean, q90 = _column(frame, "pred_mean"), _column(frame, "pred_q90")
    elif head in ("gaussian", "gaussian_censored"):
        mu, sigma = _column(frame, "pred_mean")[first], _column(frame, "pred_sigma")[first]
        if (sigma <= 0).any():
            raise ValueError("Gaussian sigma must be positive")
        probs = gt.gaussian_bin_probs(mu, sigma, edges)
        mean, q90 = _column(frame, "score"), _column(frame, "pred_q90")
    elif head == "tie":
        mu, sigma = _column(frame, "pred_logt_mu")[first], _column(frame, "pred_logt_sigma")[first]
        if (sigma <= 0).any():
            raise ValueError("log-t sigma must be positive")
        probs = gt.logt_bin_probs(mu, sigma, edges)
        m, cvar = gt.logt_mean_cvar(mu, sigma, cap)
        mean, q90 = m[prompt], logt.quantiles(mu, sigma, [0.9])[:, 0][prompt]
    elif head in ("lognormal", "lognormal_censored"):
        mu, sigma = (_column(frame, c)[first] for c in ("pred_lognormal_mu", "pred_lognormal_sigma"))
        if (sigma <= 0).any():
            raise ValueError("log-normal sigma must be positive")
        probs = gt.lognormal_bin_probs(mu, sigma, edges)
        mean, q90 = _column(frame, "pred_mean"), _column(frame, "pred_q90")
    else:
        raise ValueError(f"no scheduling adapter for head {head}")
    out = {"head": head, "table": gt.GittinsTable(gt.merge_overflow(probs), gt.support_points(edges)),
           "mean": np.clip(mean, 1.0, cap), "q90": np.clip(q90, 1.0, cap)}
    if head == "tie":
        out["cvar"] = cvar[prompt]
    return out


def make_workload(frame: pd.DataFrame, cell: dict) -> dict:
    """Partner workload: permute every test row, then draw Poisson arrival gaps."""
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
    return {"charge": "queue" if mode == "load" else mode,
            "charge_scale": 1.0 / (1.0 - rho) if mode == "load" else 1.0}


def _selection(request: dict, models=None, policies=None) -> tuple[list, list]:
    models = list(models if models is not None else request.get("models", request["runs"]))
    policies = list(policies if policies is not None else request.get("policies", ["gittins"]))
    if not models or len(set(models)) != len(models) or set(models) - set(request["runs"]):
        raise ValueError("models must be distinct keys from runs")
    if not policies or len(set(policies)) != len(policies) or set(policies) - set(POLICIES):
        raise ValueError(f"policies must be distinct selections from {POLICIES}")
    return models, policies


def policy_specs(preds: dict, request: dict, policies: list) -> dict:
    """Expand selected families without constructing or executing unused policies."""
    specs, matched = {}, set()

    def add(name, family, model=None, **parameters):
        if name in specs:
            raise ValueError(f"ambiguous policy name {name}; use unambiguous model keys")
        specs[name] = {"family": family, "model": model, **parameters}

    for family in policies:
        if family in REFERENCES:
            add(family, family)
            matched.add(family)
    points = [k for k, p in preds["pred"].items() if p["head"] == "point"]
    if len(points) > 1 and set(policies) & {"l1", "l1_preempt"}:
        raise ValueError("select exactly one point model for the L1 comparison baseline")
    for key, pred in preds["pred"].items():
        for family in policies:
            head = pred["head"]
            if head == "point" and family in ("l1", "l1_preempt"):
                add(family, family, key)
            elif head == "rank" and family == "ltr":
                add(f"ltr_{key}_plain", family, key)
                for starve, quantum in request["ltr"]:
                    add(f"ltr_{key}_w{starve:g}_q{quantum:g}", family, key, starve=starve, quantum=quantum)
            elif head == "tie" and family == "tie":
                for tau in request["tie_tau"]:
                    add(f"tie_{key}_tau{tau:g}", family, key, tau=tau)
            elif "table" in pred and family in ("gittins", "mean", "fair"):
                if family == "fair":
                    for slack in request["slack"]:
                        add(f"fair_{key}_S{slack:g}", family, key, slack=slack)
                else:
                    add(f"{family}_{key}", family, key)
            elif "table" in pred and family.startswith("gittins_"):
                mode = "none" if family == "gittins_nocharge" else family.removeprefix("gittins_").removesuffix("charge")
                add(f"{family}_{key}", "gittins", key, charge=mode)
            else:
                continue
            matched.add(family)
    if set(policies) - matched:
        raise ValueError(f"no selected model supports policies {sorted(set(policies) - matched)}")
    return specs


def build_policies(preds: dict, work: dict, cell: dict, request: dict, specs: dict | None = None) -> dict:
    if specs is None:
        specs = policy_specs(preds, request, request.get("policies", ["gittins"]))
    rows, arr, prompt = work["rows"], work["arrivals"], preds["prompt"][work["rows"]]
    prefill = cell["prefill_cost"] * work["prompt_len"]
    out = {}
    for name, spec in specs.items():
        family = spec["family"]
        pred = preds["pred"].get(spec["model"])
        charge = _charge(spec.get("charge", request["charge"]), cell["rho"])
        if family == "fcfs":
            policy = bt.Static(arr)
        elif family == "oracle_sjf":
            policy = bt.Static(work["service"])
        elif family == "oracle_srpt":
            policy = bt.Remaining(work["length"], **charge)
        elif family == "l1":
            policy = bt.Static(pred["length"][rows] + prefill)
        elif family == "l1_preempt":
            policy = bt.Remaining(pred["length"][rows], **charge)
        elif family == "mean":
            policy = bt.Static(pred["mean"][rows] + prefill)
        elif family == "gittins":
            policy = bt.Gittins(pred["table"], prompt, **charge)
        elif family == "fair":
            q90 = pred["q90"][rows]
            deadline = arr + spec["slack"] / (1.0 - cell["rho"]) * (prefill + q90)
            policy = bt.Deadline(bt.Gittins(pred["table"], prompt, **charge), deadline, q90)
        elif family == "tie":
            policy = bt.TieScore(pred["mean"][rows], pred["cvar"][rows], arr, tau=spec["tau"])
        elif family == "ltr":
            policy = bt.Static(pred["score"][rows], preemptive=True)
            if "starve" in spec:
                policy = bt.StarvationGuard(policy, spec["starve"], spec["quantum"])
        else:
            raise ValueError(f"unknown policy family {family}")
        out[name] = policy
    return out


def measure(work: dict, res: bt.SimResult, line: float) -> dict:
    """Partner metrics, retaining arrival-order warm-up/cool-down and service deciles."""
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
        mask = decile == d
        out[f"slow_d{d}"] = slowdown[mask].mean() if mask.any() else float("nan")
        out[f"lat_d{d}"] = latency[mask].mean() if mask.any() else float("nan")
    return {k: float(v) for k, v in out.items()}


def run_cell(preds: dict, cell: dict, request: dict, specs: dict | None = None) -> list[dict]:
    work = make_workload(preds["frame"], cell)
    rows = []
    for name, policy in build_policies(preds, work, cell, request, specs).items():
        res = bt.simulate(work["arrivals"], work["length"], policy, n_slots=cell["n_slots"],
                          prompt_len=work["prompt_len"], prefill_cost=cell["prefill_cost"])
        rows.append({**cell, "policy": name, **measure(work, res, 1.0 / (1.0 - cell["rho"]))})
    return rows


def _merge_provenance(target: dict, incoming: dict):
    if target["common"] != incoming["common"]:
        raise ValueError("incompatible workload/settings/seeds or implementation fingerprint; rerun required baselines")
    for section in ("identities", "predictors", "policies"):
        for key, value in incoming[section].items():
            if key in target[section] and target[section][key] != value:
                raise ValueError(f"incompatible {section}: {key}; rerun required baselines with matching artifacts")
            target[section][key] = value


def _read_saved(directory: str | Path, common: dict) -> tuple[pd.DataFrame, dict]:
    directory = Path(directory)
    path = directory / "provenance.json"
    if not path.is_file():
        raise ValueError(f"{directory}: missing standalone provenance; legacy partner rows/cell caches cannot be "
                         "reused safely. Rerun ONLY required baselines with this CLI into a fresh output directory.")
    provenance = json.loads(path.read_text())
    if provenance.get("schema") != SCHEMA or provenance.get("common") != common:
        raise ValueError(f"{directory}: incompatible provenance/settings/seeds/implementation; rerun required baselines")
    if provenance.get("rows_sha256") != _sha(directory / "rows.csv"):
        raise ValueError(f"{directory}: rows.csv hash differs from saved provenance")
    for source in provenance["predictors"].values():
        for name, expected in source["files"].items():
            file = Path(source["directory"]) / name
            if not file.is_file() or _sha(file) != expected:
                raise ValueError(f"{file}: predictor file missing or changed; cannot reuse cached model results")
    rows = pd.read_csv(directory / "rows.csv", float_precision="round_trip")
    _validate_rows(rows, provenance)
    return rows, provenance


def _validate_rows(rows: pd.DataFrame, provenance: dict):
    if rows.empty or rows.duplicated(ROW_KEY).any():
        raise ValueError("saved rows must be nonempty and uniquely keyed by workload and policy")
    expected_cells = {tuple(c[k] for k in CELL + WORKLOAD)
                      for c in build_cells({"runs": {"identity": "identity"}, **provenance["common"]["settings"]})}
    if set(provenance["identities"]) != {str(s) for s in provenance["common"]["settings"]["seeds"]}:
        raise ValueError("missing test identity for training seed")
    if set(rows["policy"]) != set(provenance["policies"]):
        raise ValueError("row policies differ from provenance")
    for policy, sub in rows.groupby("policy"):
        cells = set(sub[CELL + WORKLOAD].itertuples(index=False, name=None))
        if cells != expected_cells:
            raise ValueError(f"incomplete or unexpected workload grid for {policy}")
        model = provenance["policies"][policy]["model"]
        if model is not None:
            for seed in provenance["common"]["settings"]["seeds"]:
                if f"{model}:s{seed}" not in provenance["predictors"]:
                    raise ValueError(f"missing predictor hashes for {policy}, training seed {seed}")


def _tuned(rows: pd.DataFrame, specs: dict) -> pd.DataFrame:
    """Partner tuning: lowest mean latency across seeds, separately for each model/cell."""
    families = {}
    for name, spec in specs.items():
        if spec["family"] in ("tie", "ltr"):
            families.setdefault((spec["family"], spec["model"]), []).append(name)
    tuned_names = {name for names in families.values() for name in names}
    keep = [rows[~rows["policy"].isin(tuned_names)].assign(setting="")]
    for (family, model), names in families.items():
        sub = rows[rows["policy"].isin(names)]
        mean = sub.groupby(CELL + ["policy"])["mean_latency"].mean().reset_index()
        best = mean.loc[mean.groupby(CELL)["mean_latency"].idxmin(), CELL + ["policy"]]
        chosen = sub.merge(best, on=CELL + ["policy"])
        keep.append(chosen.assign(setting=chosen["policy"], policy=f"{family}_{model}"))
    return pd.concat(keep, ignore_index=True)


def analyze(rows: pd.DataFrame, out_dir: str | Path, n_boot: int = 10_000, seed: int = 0,
            specs: dict | None = None) -> dict:
    """Summarize partner-tuned families and paired L1 comparisons on matching workloads."""
    out_dir = Path(out_dir)
    metrics = [c for c in rows if c not in ROW_KEY]
    tuned = _tuned(rows, specs or {})
    group = tuned.groupby(CELL + ["policy"], sort=True)
    summary = group[metrics].mean()
    summary["latency_sd"] = group["mean_latency"].std()
    summary["n_workloads"] = group.size()
    summary["setting"] = group["setting"].first()
    summary = summary.reset_index()
    summary["line"] = 1.0 / (1.0 - summary["rho"])
    summary["worst_decile_slowdown"] = summary[[f"slow_d{d}" for d in range(10)]].max(axis=1)
    summary["under_line"] = summary["worst_decile_slowdown"] <= summary["line"]
    rng, paired = np.random.default_rng(seed), []
    for cell, sub in tuned.groupby(CELL, sort=True):
        wide = sub.pivot(index=WORKLOAD, columns="policy", values="mean_latency").sort_index()
        if "l1" not in wide:
            continue
        if wide.isna().any().any():
            raise ValueError("paired comparisons require identical complete workloads")
        draw = rng.integers(0, len(wide), size=(n_boot, len(wide)))
        base = wide["l1"].to_numpy()
        for policy in wide.columns.drop("l1"):
            mine = wide[policy].to_numpy()
            diff = (mine - base)[draw].mean(axis=1)
            ratio = mine[draw].mean(axis=1) / base[draw].mean(axis=1) - 1.0
            paired.append({**dict(zip(CELL, cell)), "policy": policy, "diff": float((mine - base).mean()),
                           "lo": float(np.quantile(diff, 0.025)), "hi": float(np.quantile(diff, 0.975)),
                           "change": float(mine.mean() / base.mean() - 1.0),
                           "change_lo": float(np.quantile(ratio, 0.025)),
                           "change_hi": float(np.quantile(ratio, 0.975))})
    paired = pd.DataFrame(paired, columns=CELL + ["policy", "diff", "lo", "hi", "change", "change_lo", "change_hi"])
    summary.to_csv(out_dir / "summary.csv", index=False)
    paired.to_csv(out_dir / "paired.csv", index=False)
    return {"summary": summary, "paired": paired}


def run_study(request: dict, root: str | Path, out_dir: str | Path, *, models=None, policies=None,
              combine=(), combine_only: bool = False) -> pd.DataFrame:
    """Run selected policies, safely retain compatible baselines, and never overwrite."""
    request = effective_request(request)
    models, policies = _selection(request, models, policies)
    request = {**request, "models": models, "policies": policies}
    out_dir = Path(out_dir)
    if out_dir.exists():
        raise ValueError(f"{out_dir} already exists; choose a fresh --out directory (no overwriting/cell-cache reuse)")
    provenance = {"schema": SCHEMA, "common": _common(request), "identities": {}, "predictors": {}, "policies": {}}
    previous = []
    for directory in combine:
        rows, saved = _read_saved(directory, provenance["common"])
        _merge_provenance(provenance, saved)
        previous.append(rows)
    if combine_only and not previous:
        raise ValueError("--combine-only requires at least one --combine standalone output directory")
    rows = pd.concat(previous, ignore_index=True) if previous else pd.DataFrame()
    if not rows.empty and rows.duplicated(ROW_KEY).any():
        duplicates = rows[rows.duplicated(ROW_KEY, keep=False)]
        for _, sub in duplicates.groupby(ROW_KEY):
            if not sub.drop_duplicates().shape[0] == 1:
                raise ValueError("conflicting duplicate cached result rows")
        rows = rows.drop_duplicates(ROW_KEY)
    new_rows = []
    if not combine_only:
        selected = {key: request["runs"][key] for key in models}
        model_dependent = bool(set(policies) - set(REFERENCES))
        if not model_dependent:
            selected = dict(list(selected.items())[:1])
        cells = build_cells(request)
        for seed in request["seeds"]:
            preds = load_predictors(root, selected, seed, adapt=model_dependent)
            specs = policy_specs(preds, request, policies)
            used_models = {spec["model"] for spec in specs.values()} - {None}
            current = {"common": provenance["common"], "identities": {str(seed): preds["identity"]},
                       "predictors": {f"{key}:s{seed}": value for key, value in preds["sources"].items()
                                      if key in used_models},
                       "policies": specs}
            old_policies = set(provenance["policies"])
            _merge_provenance(provenance, current)
            missing = {name: spec for name, spec in specs.items() if name not in old_policies
                       or rows.empty or not ((rows["policy"] == name) & (rows["train_seed"] == seed)).any()}
            if missing:
                for cell in cells:
                    if cell["train_seed"] == seed:
                        new_rows.extend(run_cell(preds, cell, request, missing))
    rows = pd.concat([rows, pd.DataFrame(new_rows)], ignore_index=True)
    rows = rows.sort_values(ROW_KEY, kind="stable").reset_index(drop=True)
    _validate_rows(rows, provenance)
    out_dir.mkdir(parents=True, exist_ok=False)
    rows.to_csv(out_dir / "rows.csv", index=False)
    provenance["rows_sha256"] = _sha(out_dir / "rows.csv")
    provenance["combined_from"] = [str(Path(p).resolve()) for p in combine]
    (out_dir / "request.json").write_text(json.dumps(request, indent=2, sort_keys=True) + "\n")
    (out_dir / "provenance.json").write_text(json.dumps(provenance, indent=2, sort_keys=True) + "\n")
    analyze(rows, out_dir, specs=provenance["policies"])
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--request", required=True, type=Path, help="JSON request; see experiments/cap_sched.json")
    parser.add_argument("--root", type=Path, default=Path("runs"), help="root containing <run-prefix>-s<seed>/test.parquet")
    parser.add_argument("--out", "--out_dir", required=True, type=Path,
                        help="NEW output directory; existing paths are rejected")
    parser.add_argument("--models", nargs="+", help="selected keys from request.runs (default: all configured models)")
    parser.add_argument("--policies", nargs="+", choices=POLICIES, help="selected families; default: gittins only")
    parser.add_argument("--combine", "--reuse", action="extend", nargs="+", default=[], type=Path,
                        help="compatible standalone output directories; repeatable")
    parser.add_argument("--combine-only", action="store_true", help="combine saved rows without running any simulation")
    args = parser.parse_args(argv)
    try:
        rows = run_study(json.loads(args.request.read_text()), args.root, args.out, models=args.models,
                         policies=args.policies, combine=args.combine, combine_only=args.combine_only)
    except (ValueError, KeyError, OSError) as exc:
        parser.exit(2, f"sched_study: {exc}\n")
    print(f"Wrote {len(rows)} rows to {args.out}")


if __name__ == "__main__":
    main()
