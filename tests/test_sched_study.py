"""Tests for the scheduling experiment on small fake predictions."""
import json

import numpy as np
import pandas as pd
import pytest

from lenrank import dist as distmod
from lenrank import sched_study as ss

CAP, N_BINS = 2048, 64


def write_runs(root, n_prompts=40, k=20, seed=0):
    """One fake run per head, all on the same rows."""
    rng = np.random.default_rng(seed)
    edges = distmod.make_log_bins(CAP, N_BINS)
    center = rng.uniform(2.0, 6.5, n_prompts)
    spread = rng.uniform(0.2, 0.7, n_prompts)
    pid = np.repeat(np.arange(n_prompts), k)
    length = np.clip(np.round(np.exp(center[pid] + spread[pid] * rng.standard_normal(pid.size))), 1, CAP)
    base = pd.DataFrame({"conversation_id": [f"c{p}" for p in pid], "model": "m",
                         "prompt_len": rng.integers(5, 200, n_prompts)[pid], "resp_len": length.astype(int),
                         "prompt_hash": [f"h{p}" for p in pid], "censored": length >= CAP})
    guess = center + 0.15 * rng.standard_normal(n_prompts)
    grid = np.log(np.sqrt(edges[:-1] * edges[1:]))
    probs = np.exp(-0.5 * ((grid[None, :] - guess[:, None]) / spread[:, None]) ** 2)
    probs = np.concatenate([probs, np.full((n_prompts, 1), 1e-4)], axis=1)
    probs /= probs.sum(axis=1, keepdims=True)
    q90 = distmod.quantiles(probs, edges, [0.9])[:, 0]
    mean = distmod.mean_length(probs, edges)
    frames = {
        "dist": base.assign(score=mean[pid], pred_mean=mean[pid], pred_q90=q90[pid]),
        "l1": base.assign(score=guess[pid], pred_len=np.exp(guess)[pid]),
        "gaussian": base.assign(score=mean[pid], pred_mean=mean[pid], pred_sigma=(0.5 * mean)[pid], pred_q90=(1.64 * mean)[pid]),
        "tie": base.assign(score=mean[pid], pred_logt_mu=guess[pid], pred_logt_sigma=spread[pid]),
        "lognormal": base.assign(score=mean[pid], pred_lognormal_mu=guess[pid], pred_lognormal_sigma=spread[pid],
                                 pred_mean=np.exp(guess + 0.5 * spread**2)[pid],
                                 pred_q90=np.exp(guess + 1.2816 * spread)[pid]),
        "listmle": base.assign(score=guess[pid]),
    }
    for head, frame in frames.items():
        for s in (0, 1):
            run = root / f"{head}-1x-s{s}"
            run.mkdir(parents=True)
            frame.to_parquet(run / "test.parquet", index=False)
            (run / "meta.json").write_text(json.dumps({"loss": head, "cap": CAP, "n_bins": N_BINS if head == "dist" else None,
                                                       "args": {"cap": CAP, "n_bins": N_BINS}}))
            if head == "dist":
                np.save(run / "test_probs.npy", probs[pid].astype(np.float32))
    return {"dist_1x": "dist-1x", "l1_1x": "l1-1x", "gaussian_1x": "gaussian-1x", "tie_20x": "tie-1x",
            "lognormal_1x": "lognormal-1x", "listmle_1x": "listmle-1x"}


@pytest.fixture(scope="module")
def study(tmp_path_factory):
    root = tmp_path_factory.mktemp("runs")
    request = {"study": "t", "runs": write_runs(root), "ours": "dist_1x", "seeds": [0, 1], "sim_seeds": 2,
               "loads": [0.6, 0.9], "slots": [1, 2], "prefill_cost": [0.05], "slack": [1, 4],
               "tie_tau": [300, 1200], "ltr": [[4000, 500]]}
    cells = ss.build_cells(request)
    rows = []
    for cell in cells:
        rows += ss.run_cell(ss.load_predictors(root, request["runs"], cell["train_seed"]), cell, request)
    return root, request, cells, pd.DataFrame(rows)


def test_cells_cover_the_grid(study):
    _, request, cells, _ = study
    assert len(cells) == 2 * 2 * 1 * 2 * 2
    assert len({json.dumps(c, sort_keys=True) for c in cells}) == len(cells)


def test_simulation_seeds_can_start_anywhere(study):
    _, request, cells, _ = study
    later = ss.build_cells({**request, "sim_seed_start": 100})
    assert len(later) == len(cells) and {c["sim_seed"] for c in later} == {100, 101}


def test_request_validation(study):
    _, request, _, _ = study
    assert ss.build_cells({**request, "charge": "queue"})
    for bad in ({"loads": [1.0]}, {"slots": [0]}, {"ours": "nope"}, {"sim_seeds": 0}, {"slack": [0]}, {"extra": 1},
                {"charge": "sometimes"}):
        with pytest.raises(ValueError):
            ss.build_cells({**request, **bad})


def test_every_policy_runs_in_every_cell(study):
    _, request, cells, rows = study
    want = {"fcfs", "l1", "l1_preempt", "mean64", "gittins", "gittins_nocharge", "gittins_owncharge",
            "gittins_queuecharge", "gittins_gaussian_1x", "gittins_lognormal_1x",
            "gittins_tie_20x", "fair_S1", "fair_S4", "tie_tau300", "tie_tau1200", "ltr_plain", "ltr_w4000_q500",
            "oracle_sjf", "oracle_srpt"}
    assert set(rows["policy"]) == want
    assert len(rows) == len(want) * len(cells)
    assert rows[["mean_latency", "p90_latency", "mean_slowdown", "p99_slowdown", "share_over_line"]
                + [f"slow_d{d}" for d in range(10)]].notna().all().all()
    assert rows["share_over_line"].between(0, 1).all()
    fcfs, srpt = (rows[rows["policy"] == p]["share_over_line"].mean() for p in ("fcfs", "oracle_srpt"))
    assert srpt < fcfs
    assert (rows["mean_slowdown"] >= 1 - 1e-9).all()


def test_workload_hits_the_requested_load(study):
    root, request, cells, _ = study
    preds = ss.load_predictors(root, request["runs"], 0)
    for cell in cells[:4]:
        w = ss.make_workload(preds["frame"], cell)
        rate = (len(w["arrivals"]) - 1) / (w["arrivals"][-1] - w["arrivals"][0])
        assert rate * w["service"].mean() / cell["n_slots"] == pytest.approx(cell["rho"], rel=0.08)
        assert sorted(w["rows"].tolist()) == list(range(len(preds["frame"])))
    again = ss.make_workload(preds["frame"], cells[0])
    np.testing.assert_array_equal(again["arrivals"], ss.make_workload(preds["frame"], cells[0])["arrivals"])


def test_charge_setting_picks_the_main_rule(study):
    root, request, cells, _ = study
    preds = ss.load_predictors(root, request["runs"], 0)
    work = ss.make_workload(preds["frame"], cells[0])
    load = ss.build_policies(preds, work, cells[0], request)
    queue = ss.build_policies(preds, work, cells[0], {**request, "charge": "queue"})
    scale = 1.0 / (1.0 - cells[0]["rho"])
    assert (load["gittins"].charge, load["gittins"].charge_scale) == ("queue", pytest.approx(scale))
    assert (load["gittins_queuecharge"].charge, load["gittins_queuecharge"].charge_scale) == ("queue", 1.0)
    assert load["l1_preempt"].charge_scale == load["oracle_srpt"].charge_scale == pytest.approx(scale)
    assert load["fair_S1"].charge_scale == pytest.approx(scale) and load["ltr_plain"].charge == "none"
    assert queue["gittins"].charge_scale == 1.0 and "gittins_loadcharge" in queue and "gittins_queuecharge" not in queue
    assert queue["gittins_loadcharge"].charge_scale == pytest.approx(scale)


def test_orderings_that_must_hold(study):
    _, _, _, rows = study
    mean = rows.groupby("policy")["mean_latency"].mean()
    assert mean["oracle_srpt"] < mean["oracle_sjf"] < mean["fcfs"]
    assert mean["oracle_srpt"] <= mean["gittins"] < mean["fcfs"]
    assert mean["l1"] < mean["fcfs"]
    non_preemptive = rows[rows["policy"].isin(["fcfs", "l1", "mean64", "oracle_sjf", "tie_tau300"])]
    assert (non_preemptive["preemptions_per_request"] == 0).all()
    assert (rows.loc[rows["policy"] == "gittins", "preemptions_per_request"] > 0).all()


def test_tighter_deadlines_make_more_requests_urgent_and_pull_toward_fcfs(study):
    _, _, _, rows = study
    busy = rows[rows["rho"] == 0.9]
    mean = busy.groupby("policy")["mean_latency"].mean()
    assert mean["gittins"] <= mean["fair_S4"] * (1 + 1e-9) <= mean["fair_S1"] * (1 + 1e-9) * (1 + 1e-9)


def test_analyze_writes_summary_and_paired_tables(study, tmp_path):
    _, request, _, rows = study
    out = ss.analyze(rows, tmp_path / "analysis", n_boot=500)
    summary, paired = out["summary"], out["paired"]
    for name in ("summary.csv", "paired.csv", "summary.md", "rows.csv"):
        assert (tmp_path / "analysis" / name).is_file()
    assert {"tie", "ltr"} <= set(summary["policy"]) and not summary["policy"].str.startswith("tie_tau").any()
    cell = summary[(summary["rho"] == 0.9) & (summary["n_slots"] == 1)].set_index("policy")
    best_tie = rows[(rows["rho"] == 0.9) & (rows["n_slots"] == 1) & rows["policy"].str.startswith("tie_tau")]
    assert cell.loc["tie", "mean_latency"] == pytest.approx(best_tie.groupby("policy")["mean_latency"].mean().min())
    assert cell.loc["fcfs", "line"] == pytest.approx(10.0)
    assert cell.loc["fcfs", "worst_decile_slowdown"] == pytest.approx(
        max(cell.loc["fcfs", f"slow_d{d}"] for d in range(10)))
    assert cell.loc["fcfs", "n_workloads"] == 4
    p = paired[(paired["rho"] == 0.9) & (paired["n_slots"] == 1)].set_index("policy")
    assert "l1" not in p.index
    direct = (rows[(rows["rho"] == 0.9) & (rows["n_slots"] == 1)]
              .pivot_table(index=["train_seed", "sim_seed"], columns="policy", values="mean_latency"))
    assert p.loc["gittins", "diff"] == pytest.approx((direct["gittins"] - direct["l1"]).mean())
    assert p.loc["gittins", "lo"] <= p.loc["gittins", "diff"] <= p.loc["gittins", "hi"]
    assert p.loc["oracle_srpt", "hi"] < 0


def test_lognormal_predictions_become_a_gittins_table(study):
    root, request, _, rows = study
    pred = ss.load_predictors(root, request["runs"], 0)["pred"]["lognormal_1x"]
    frame = pd.read_parquet(root / "lognormal-1x-s0" / "test.parquet")
    assert pred["head"] == "lognormal" and pred["table"].tail.shape == (40, N_BINS)
    assert pred["table"].tail[:, 0] == pytest.approx(1.0)
    assert pred["mean"] == pytest.approx(np.clip(frame["pred_mean"], 1, CAP))
    assert pred["q90"] == pytest.approx(np.clip(frame["pred_q90"], 1, CAP))
    lat = rows.groupby("policy")["mean_latency"].mean()
    assert lat["gittins_lognormal_1x"] < lat["fcfs"]


@pytest.mark.parametrize("plain", ["gaussian", "lognormal"])
def test_cap_aware_heads_are_read_like_the_plain_ones(study, tmp_path, plain):
    root = study[0]
    for name in ("dist-1x-s0", f"{plain}-1x-s0"):
        (tmp_path / name).symlink_to(root / name)
    run = tmp_path / f"{plain}_censored-1x-s0"
    run.mkdir()
    (run / "test.parquet").symlink_to(root / f"{plain}-1x-s0" / "test.parquet")
    meta = json.loads((root / f"{plain}-1x-s0" / "meta.json").read_text())
    (run / "meta.json").write_text(json.dumps({**meta, "loss": f"{plain}_censored"}))
    runs = {"dist_1x": "dist-1x", "plain": f"{plain}-1x", "capped": f"{plain}_censored-1x"}
    pred = ss.load_predictors(tmp_path, runs, 0)["pred"]
    assert pred["capped"]["table"].tail == pytest.approx(pred["plain"]["table"].tail)
    assert pred["capped"]["mean"] == pytest.approx(pred["plain"]["mean"])
