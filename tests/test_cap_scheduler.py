"""Tiny offline workloads for selective, provenance-checked standalone scheduling."""
import json
import shutil
import subprocess
import sys
import uuid
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.special import ndtr

from lenrank import dist as distmod
from lenrank import sched_study as ss
from lenrank.sim import batching as bt
from lenrank.sim import gittins as gt
from lenrank.sim.simulator import simulate_queue


@pytest.fixture
def study():
    root = Path(__file__).resolve().parent / f".cap-scheduler-{uuid.uuid4().hex}"
    root.mkdir()
    rng = np.random.default_rng(42)
    n = 32
    pid = np.repeat(np.arange(n // 2), 2)
    base = pd.DataFrame({"conversation_id": [f"c{i}" for i in pid],
                         "prompt_hash": [f"h{i}" for i in pid], "model": "generator",
                         "prompt_len": np.repeat(rng.integers(1, 20, n // 2), 2),
                         "resp_len": rng.integers(1, 33, n), "censored": False})
    mu = np.repeat(rng.uniform(2, 20, n // 2), 2)
    frames = {
        "g": base.assign(pred_mean=mu, pred_sigma=3.0, score=np.clip(mu, 1, 32),
                         pred_q90=np.minimum(mu + 4, 32)),
        "ln": base.assign(pred_lognormal_mu=np.log(mu), pred_lognormal_sigma=0.4,
                          pred_mean=mu, pred_q90=np.minimum(mu * 1.5, 32)),
        "old": base.assign(pred_lognormal_mu=np.log(mu), pred_lognormal_sigma=0.4,
                           pred_mean=mu, pred_q90=np.minimum(mu * 1.5, 32)),
        "l1": base.assign(pred_len=mu),
        "rank": base.assign(score=mu),
        "tie": base.assign(pred_logt_mu=np.log(mu), pred_logt_sigma=0.4),
    }
    heads = {"g": "gaussian_censored", "ln": "lognormal_censored", "old": "lognormal",
             "l1": "l1", "rank": "listmle", "tie": "tie"}
    for key, frame in frames.items():
        for seed in (0, 1):
            run = root / f"{key}-s{seed}"
            run.mkdir()
            frame.to_parquet(run / "test.parquet", index=False)
            meta = {"loss": heads[key], "args": {"seed": seed, "n_bins": 8}}
            if key == "g":
                meta["cap"] = 32
            else:
                meta["args"]["cap"] = 32
            (run / "meta.json").write_text(json.dumps(meta))
    request = {"runs": {k: k for k in frames} | {"unused": "does-not-exist"},
               "seeds": [0, 1], "sim_seeds": 2, "sim_seed_start": 100,
               "loads": [0.7], "slots": [1, 2], "prefill_cost": [0.015]}
    try:
        yield root, request
    finally:
        shutil.rmtree(root)


def _ordered(rows):
    return rows.sort_values(ss.ROW_KEY).reset_index(drop=True).sort_index(axis=1)


def test_default_selects_only_gittins_and_does_not_read_other_models(study, monkeypatch):
    root, request = study
    adapted, executed = [], []
    adapter, simulate = ss._predictor, bt.simulate

    def selected(head, *args):
        adapted.append(head)
        assert head == "gaussian_censored"
        return adapter(head, *args)

    def counted(*args, **kwargs):
        executed.append(type(args[2]))
        return simulate(*args, **kwargs)

    monkeypatch.setattr(ss, "_predictor", selected)
    monkeypatch.setattr(bt, "simulate", counted)
    rows = ss.run_study(request, root, root / "selected", models=["g"])
    assert set(rows["policy"]) == {"gittins_g"}
    assert adapted == ["gaussian_censored"] * 2
    assert executed == [bt.Gittins] * len(ss.build_cells(request))
    saved = json.loads((root / "selected" / "provenance.json").read_text())
    assert set(saved["predictors"]) == {"g:s0", "g:s1"}
    assert saved["predictors"]["g:s0"]["files"].keys() == {"meta.json", "test.parquet"}
    assert json.loads((root / "selected" / "request.json").read_text())["models"] == ["g"]


def test_reference_only_does_not_construct_any_model_policy(study, monkeypatch):
    root, request = study

    def unwanted(*args, **kwargs):
        pytest.fail("reference-only selection adapted a model")

    monkeypatch.setattr(ss, "_predictor", unwanted)
    monkeypatch.setattr(bt, "Gittins", unwanted)
    rows = ss.run_study(request, root, root / "references", models=["g", "unused"],
                        policies=["fcfs", "oracle_sjf", "oracle_srpt"])
    assert set(rows["policy"]) == set(ss.REFERENCES)


def test_incremental_and_separate_combining_equal_joint_run(study, monkeypatch):
    root, request = study
    baseline = ss.run_study(request, root, root / "baseline", models=["l1"],
                            policies=["l1", "fcfs"])
    new = ss.run_study(request, root, root / "new", models=["g", "ln"])
    incremental = ss.run_study(request, root, root / "incremental", models=["g", "ln"],
                               combine=[root / "baseline"])
    joint = ss.run_study(request, root, root / "joint", models=["g", "ln", "l1"],
                         policies=["gittins", "l1", "fcfs"])
    pd.testing.assert_frame_equal(_ordered(incremental), _ordered(joint), check_exact=True)
    pd.testing.assert_frame_equal(_ordered(pd.concat([baseline, new])), _ordered(joint), check_exact=True)

    def unwanted(*args, **kwargs):
        pytest.fail("combining/reusing results executed a simulation")

    monkeypatch.setattr(bt, "simulate", unwanted)
    combined = ss.run_study(request, root, root / "combined", combine=[root / "baseline", root / "new"],
                            combine_only=True)
    cached = ss.run_study(request, root, root / "cached", models=["g", "ln"], combine=[root / "new"])
    pd.testing.assert_frame_equal(_ordered(combined), _ordered(joint), check_exact=True)
    pd.testing.assert_frame_equal(_ordered(cached), _ordered(new), check_exact=True)
    summary = pd.read_csv(root / "combined" / "summary.csv")
    paired = pd.read_csv(root / "combined" / "paired.csv")
    assert set(paired["policy"]) == {"fcfs", "gittins_g", "gittins_ln"}
    assert (summary["n_workloads"] == 4).all()


@pytest.mark.parametrize("change", [{"loads": [0.8]}, {"slots": [8]}, {"prefill_cost": [0.02]},
                                  {"sim_seed_start": 200}, {"sim_seeds": 3}, {"seeds": [0]},
                                  {"charge": "none"}, {"slack": [2]}, {"tie_tau": [30]},
                                  {"ltr": [[10, 2]]}])
def test_incompatible_settings_cannot_reuse_baselines(study, change):
    root, request = study
    ss.run_study(request, root, root / "base", models=["l1"], policies=["l1"])
    with pytest.raises(ValueError, match="incompatible"):
        ss.run_study({**request, **change}, root, root / "rejected", models=["g"], combine=[root / "base"])
    assert not (root / "rejected").exists()


@pytest.mark.parametrize("column,value", [("conversation_id", "other"), ("resp_len", 31),
                                         ("prompt_len", 55), ("prompt_hash", "different"),
                                         ("model", "different"), ("censored", True)])
def test_test_identity_must_match_exactly(study, column, value):
    root, request = study
    ss.run_study(request, root, root / "base", models=["l1"], policies=["l1"])
    file = root / "g-s0" / "test.parquet"
    frame = pd.read_parquet(file)
    frame.loc[0, column] = value
    frame.to_parquet(file, index=False)
    with pytest.raises(ValueError, match="incompatible identities"):
        ss.run_study(request, root, root / "bad", models=["g"], combine=[root / "base"])


def test_caps_and_seed_metadata_are_checked(study):
    root, request = study
    ss.run_study(request, root, root / "base", models=["l1"], policies=["l1"])
    file = root / "g-s0" / "meta.json"
    meta = json.loads(file.read_text())
    meta["cap"] = 64
    file.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="incompatible identities"):
        ss.run_study(request, root, root / "cap-bad", models=["g"], combine=[root / "base"])
    with pytest.raises(ValueError, match="different test rows"):
        ss.load_predictors(root, {"g": "g", "l1": "l1"}, 0)
    meta["args"]["seed"] = 1
    file.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="training seed"):
        ss.load_predictors(root, {"g": "g"}, 0)


def test_legacy_rows_implementation_changes_and_modified_files_are_rejected(study, monkeypatch):
    root, request = study
    legacy = root / "partner"
    legacy.mkdir()
    (legacy / "rows.csv").write_text("policy\nl1\n")
    with pytest.raises(ValueError, match="legacy partner.*Rerun ONLY"):
        ss.run_study(request, root, root / "bad-legacy", models=["g"], combine=[legacy])
    ss.run_study(request, root, root / "base", models=["l1"], policies=["l1"])
    implementation = ss._implementation
    monkeypatch.setattr(ss, "_implementation", lambda: {**implementation(), "different_simulator": True})
    with pytest.raises(ValueError, match="incompatible provenance"):
        ss.run_study(request, root, root / "bad-code", models=["g"], combine=[root / "base"])
    monkeypatch.setattr(ss, "_implementation", implementation)
    file = root / "l1-s0" / "test.parquet"
    frame = pd.read_parquet(file)
    frame["pred_len"] += 1
    frame.to_parquet(file, index=False)
    with pytest.raises(ValueError, match="predictor file missing or changed"):
        ss.run_study(request, root, root / "bad-hash", models=["g"], combine=[root / "base"])


def test_no_overwriting_and_raw_row_integrity(study):
    root, request = study
    ss.run_study(request, root, root / "out", models=["g"])
    with pytest.raises(ValueError, match="already exists"):
        ss.run_study(request, root, root / "out", models=["ln"])
    with (root / "out" / "rows.csv").open("a") as stream:
        stream.write("\n")
    with pytest.raises(ValueError, match="rows.csv hash"):
        ss.run_study(request, root, root / "bad", models=["ln"], combine=[root / "out"])


def test_adapters_keep_cap_tail_mass_and_legacy_lognormal(study):
    root, _ = study
    preds = ss.load_predictors(root, {"g": "g", "ln": "ln", "old": "old"}, 0)
    g, ln, old = (preds["pred"][k] for k in ("g", "ln", "old"))
    np.testing.assert_array_equal(ln["table"].tail, old["table"].tail)
    frame = pd.read_parquet(root / "g-s0" / "test.parquet")
    np.testing.assert_array_equal(g["mean"], frame["score"])
    assert g["table"].tail.shape == (16, 8)
    np.testing.assert_allclose(g["table"].tail[:, 0], 1)
    edges = distmod.make_log_bins(32, 8)
    for probs in (gt.gaussian_bin_probs([50], [10], edges),
                  gt.lognormal_bin_probs([np.log(50)], [0.4], edges)):
        merged = gt.merge_overflow(probs)
        assert merged.sum() == pytest.approx(1)
        assert merged[0, -1] == pytest.approx(probs[0, -1] + probs[0, -2])
        assert merged[0, -1] > 0.9
    p = gt.gaussian_bin_probs([20], [3], edges)
    assert p[0, -1] == pytest.approx(1 - ndtr((32 - 20) / 3))


def test_every_optional_policy_and_charge_semantics(study):
    root, raw = study
    request = ss.effective_request(raw)
    preds = ss.load_predictors(root, {k: k for k in ("g", "ln", "old", "l1", "rank", "tie")}, 0)
    cell = ss.build_cells(request)[0]
    work = ss.make_workload(preds["frame"], cell)
    specs = ss.policy_specs(preds, request, list(ss.POLICIES))
    policies = ss.build_policies(preds, work, cell, request, specs)
    assert policies["gittins_g"].charge == "queue"
    assert policies["gittins_nocharge_g"].charge == "none"
    assert policies["gittins_owncharge_g"].charge == "own"
    assert policies["gittins_loadcharge_g"].charge_scale == pytest.approx(1 / (1 - cell["rho"]))
    assert policies["gittins_queuecharge_g"].charge_scale == 1
    result = ss.run_cell(preds, cell, request, specs)
    assert {r["policy"] for r in result} == set(specs)
    assert all(np.isfinite(r["mean_latency"]) and r["mean_slowdown"] >= 1 - 1e-10 for r in result)
    with pytest.raises(ValueError, match="no selected model supports"):
        ss.policy_specs(ss.load_predictors(root, {"g": "g"}, 0), request, ["l1"])
    tuned = ss._tuned(pd.DataFrame(result), specs)
    for family, model in (("ltr", "rank"), ("tie", "tie")):
        selected = tuned[tuned["policy"] == f"{family}_{model}"]
        raw = pd.DataFrame(result)
        candidates = raw[raw["policy"].str.startswith(f"{family}_{model}_")]
        assert len(selected) == 1
        assert selected["mean_latency"].iloc[0] == candidates["mean_latency"].min()


def test_reference_cache_needs_identity_not_predictor_outputs(study):
    root, request = study
    ss.run_study(request, root, root / "ref", models=["g"], policies=["fcfs"])
    provenance = json.loads((root / "ref" / "provenance.json").read_text())
    assert provenance["predictors"] == {}
    frame = pd.read_parquet(root / "g-s0" / "test.parquet")
    frame["pred_mean"] += 0.1
    frame.to_parquet(root / "g-s0" / "test.parquet", index=False)
    rows = ss.run_study(request, root, root / "plus", models=["g"], combine=[root / "ref"])
    assert set(rows["policy"]) == {"fcfs", "gittins_g"}


def test_partner_arrival_draws_are_unchanged(study):
    root, request = study
    preds = ss.load_predictors(root, {"g": "g"}, 0)
    cell = ss.build_cells(request)[0]
    work = ss.make_workload(preds["frame"], cell)
    rng = np.random.default_rng(100)
    order, gaps = rng.permutation(32), rng.exponential(1.0, 32)
    np.testing.assert_array_equal(work["rows"], order)
    service = 0.015 * preds["frame"]["prompt_len"].to_numpy()[order] + preds["frame"]["resp_len"].to_numpy()[order]
    np.testing.assert_array_equal(work["arrivals"], np.cumsum(gaps) / (0.7 / service.mean()))


@pytest.mark.parametrize("kind", ["fcfs", "sjf", "srpt"])
def test_single_slot_preserves_existing_simulator(kind):
    arrivals = np.array([0, 0.3, 0.7, 1.1])
    lengths = np.array([8, 3, 2, 1])
    policy = {"fcfs": bt.Static(arrivals), "sjf": bt.Static(lengths), "srpt": bt.Remaining(lengths)}[kind]
    actual = bt.simulate(arrivals, lengths, policy)
    if kind == "srpt":
        expected = [14, 6.3, 3.7, 2.1]
    else:
        expected = simulate_queue(arrivals, lengths, arrivals if kind == "fcfs" else lengths)
    np.testing.assert_allclose(actual.completion, expected)


def test_gittins_point_mass_and_two_point_semantics():
    table = gt.GittinsTable([[0, 1], [0.5, 0.5]], [2, 10], floor=0)
    for age in (0, 1, 3, 9):
        assert table.rank(0, age) == pytest.approx(10 - age)
        assert table.mean_left(0, age) == pytest.approx(10 - age)
    assert table.rank(1, 0) == pytest.approx(4)
    assert table.rank(1, 0, setup=4) == pytest.approx(10)
    assert table.mean_left(1, 0) == pytest.approx(6)
    assert table.next_review(1, 2) == 10


def test_cli_runs_saved_predictions_and_combine_only(study):
    root, request = study
    file = root / "request.json"
    file.write_text(json.dumps(request))
    command = [sys.executable, "-m", "lenrank.sched_study", "--request", str(file), "--root", str(root)]
    completed = subprocess.run(command + ["--out_dir", str(root / "cli"), "--models", "g"],
                               capture_output=True, text=True)
    assert completed.returncode == 0, completed.stderr
    assert "Wrote 8 rows" in completed.stdout
    combined = subprocess.run(command + ["--out", str(root / "cli-combined"), "--reuse", str(root / "cli"),
                                         "--combine-only"], capture_output=True, text=True)
    assert combined.returncode == 0, combined.stderr


@pytest.mark.parametrize("bad", [{"loads": [float("nan")]}, {"slots": [1.5]}, {"seeds": [0, 0]},
                               {"sim_seeds": 1.5}, {"prefill_cost": [-1]}, {"slack": []},
                               {"tie_tau": [0]}, {"charge": "bad"}, {"ltr": [[1, float("inf")]]},
                               {"extra": True}])
def test_request_validation(study, bad):
    _, request = study
    with pytest.raises(ValueError):
        ss.build_cells({**request, **bad})
