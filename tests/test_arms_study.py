"""Tests for lenrank.arms_study and the Modal arm-study launcher (CPU, tiny encoder)."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from lenrank import arms_study as A
from lenrank import eval_dist, train
from lenrank.testing_utils import build_tiny_encoder, make_fake_processed

pytest.importorskip("modal")

from scripts import modal_arms_study as launcher  # noqa: E402

MODEL = launcher.MODEL_TAG


def fake_split(n_prompts: int, k: int, seed: int) -> pd.DataFrame:
    """n_prompts prompts with k sampled answers each, in the arm schema."""
    base = make_fake_processed(n_prompts, models_=(MODEL,), seed=seed)
    rng = np.random.default_rng(seed + 1)
    rows = base.loc[base.index.repeat(k)].reset_index(drop=True)
    rows["sample_idx"] = np.tile(np.arange(k, dtype=np.int32), n_prompts)
    noise = np.exp(0.4 * rng.standard_normal(len(rows)))
    rows["resp_len"] = np.clip(np.round(rows["resp_len"] * noise), 1, 2048).astype(np.int32)
    rows["censored"] = rows["resp_len"] >= 2048
    rows["prompt_hash"] = f"s{seed}-" + rows["prompt_hash"]
    rows["conversation_id"] = rows["prompt_hash"] + "-" + rows["sample_idx"].astype(str)
    return rows


@pytest.fixture(scope="module")
def study(tmp_path_factory):
    root = tmp_path_factory.mktemp("arms")
    enc = build_tiny_encoder(root / "enc")
    val, test = fake_split(60, 4, seed=1), fake_split(80, 6, seed=2)
    pool = fake_split(240, 4, seed=3)
    arms = {"arm_1x": pool[pool["sample_idx"] == 0],
            "arm_4x": pool[pool["prompt_hash"].isin(pool["prompt_hash"].unique()[:60])]}
    assert len(arms["arm_1x"]) == len(arms["arm_4x"]) == 240  # equal budget
    for arm, frame in arms.items():
        (root / "arms" / arm).mkdir(parents=True)
        frame.reset_index(drop=True).to_parquet(root / "arms" / arm / "train.parquet", index=False)
        val.to_parquet(root / "arms" / arm / "val.parquet", index=False)
        test.to_parquet(root / "arms" / arm / "test.parquet", index=False)
    request = {"action": "launch", "study": "unit", "heads": ["dist", "l1", "gaussian"], "arms": ["1x", "4x"],
               "seeds": [0, 1], "epochs": 3, "patience": 2, "max_train": None, "arms_name": "arms"}
    specs = launcher.build_specs(request)
    runs = root / "runs"
    for spec in specs:
        argv = launcher.train_argv({**spec, "encoder": str(enc), "learning_rate": 2e-3}, root / "arms" / spec["arm"], runs)
        train.main(argv + ["--device", "cpu", "--bench_bs1", "0"])
    return {"root": root, "runs": runs, "specs": specs, "test": test, "request": request}


def test_specs_differ_only_in_head_arm_and_seed(study):
    specs = study["specs"]
    assert [s["run_id"] for s in specs][:3] == ["dist-1x-s0", "dist-1x-s1", "dist-4x-s0"] and len(specs) == 12
    shared = {json.dumps({k: v for k, v in s.items() if k not in ("head", "arm", "seed", "run_id")}, sort_keys=True) for s in specs}
    assert len(shared) == 1
    assert A.parse_run_id("dist-20x-s2") == {"head": "dist", "arm": "20x", "seed": 2}
    assert A.parse_run_id("gaussian-20ep-s0-20261129-v2-1x") is None
    assert A.run_id("l1", "arm_4x", 1) == "l1-4x-s1"


def test_request_validation(tmp_path, study):
    path = tmp_path / "request.json"
    path.write_text(json.dumps({k: v for k, v in study["request"].items() if k not in ("action", "max_train", "arms_name")}))
    request = launcher.load_request(path)
    assert request["action"] == "launch" and request["max_train"] is None and request["arms_name"] == "qwen_arms_v1"
    assert request["include"] == [] and launcher.build_specs({**request, "heads": ["tie"]})[0]["run_id"] == "tie-1x-s0"
    path.write_text(json.dumps({**study["request"], "include": ["unit"]}))
    with pytest.raises(ValueError, match="include"):
        launcher.load_request(path)
    for bad in ({"heads": ["bucket"]}, {"arms": ["2x"]}, {"seeds": [0, 0]}, {"epochs": 0}, {"patience": 0}, {"seeds": []}):
        with pytest.raises(ValueError):
            launcher.build_specs({**request, **bad})
    path.write_text(json.dumps({**study["request"], "study": "a/b"}))
    with pytest.raises(ValueError, match="single path component"):
        launcher.load_request(path)
    path.write_text(json.dumps({**study["request"], "gpu": "A100"}))
    with pytest.raises(ValueError, match="extra"):
        launcher.load_request(path)


def test_pinball_and_quantile_predictions():
    y = np.array([10.0, 10.0, 10.0])
    np.testing.assert_allclose(A.pinball(y, [10.0, 20.0, 0.0], 0.9), [0.0, 1.0, 9.0])
    df = pd.DataFrame({"pred_len": [5.0, 5000.0], "pred_mean": [100.0, 100.0], "pred_sigma": [10.0, 10.0]})
    point = A.quantile_predictions({"df": df, "kind": "point", "run": "p"}, 2048)
    np.testing.assert_allclose(point, [[5, 5, 5], [2048, 2048, 2048]])
    gauss = A.quantile_predictions({"df": df, "kind": "gaussian", "run": "g"}, 2048)
    np.testing.assert_allclose(gauss[0], [100.0, 100 + 10 * 1.2815515655, 100 + 10 * 1.6448536270], rtol=1e-8)


def test_paired_bootstrap_recovers_a_known_difference():
    rng = np.random.default_rng(0)
    base = rng.gamma(2.0, 50.0, size=(1, 400))
    a = base + rng.normal(0, 1, size=(3, 400)) + 5.0  # a is worse by 5 on every prompt
    b = base + rng.normal(0, 1, size=(3, 400))
    res = A.paired_bootstrap(a, b, n_boot=2000, seed=1)
    assert res["diff"] == pytest.approx(a.mean() - b.mean()) and res["ci_lo"] < res["diff"] < res["ci_hi"]
    assert 4.5 < res["ci_lo"] and res["ci_hi"] < 5.5 and res["p_two_sided"] == 0.0  # pairing removes the prompt noise
    same = A.paired_bootstrap(b[:1], b[:1], n_boot=200)
    assert same["diff"] == 0 and same["ci_lo"] == same["ci_hi"] == 0 and same["p_two_sided"] == 1.0
    with pytest.raises(ValueError, match="same prompts"):
        A.paired_bootstrap(a, b[:, :10])


def test_analyze_end_to_end(study):
    out = study["root"] / "analysis"
    res = A.analyze(study["runs"], out, n_boot=300)
    per_run, summary, pairwise = res["per_run"], res["summary"], res["pairwise"]
    assert len(per_run) == 12 and set(per_run["head"]) == {"dist", "l1", "gaussian"}
    assert per_run["selected_epoch"].between(1, 3).all() and (per_run["n_prompts"] == 80).all() and (per_run["n"] == 480).all()
    # The per-run CRPS equals what lenrank.eval_dist reports for the same predictions.
    eval_dist.main(["--preds_dir", str(study["runs"]), "--runs", "dist-4x-s1", "--split", "test",
                    "--out_dir", str(study["root"] / "eval_one")])
    ref = pd.read_csv(study["root"] / "eval_one" / "metrics.csv").iloc[0]
    row = per_run[(per_run["head"] == "dist") & (per_run["arm"] == "4x") & (per_run["seed"] == 1)].iloc[0]
    assert row["crps"] == pytest.approx(ref["crps"]) and row["kendall_tau_b"] == pytest.approx(ref["kendall_tau_b"])
    # A point forecast's pinball loss at the median is half its absolute error (= its CRPS).
    l1 = per_run[per_run["head"] == "l1"]
    np.testing.assert_allclose(l1["pinball_50"], 0.5 * l1["crps"], rtol=1e-9)
    assert l1["below_q90"].isna().all() and per_run.loc[per_run["head"] != "l1", "below_q90"].between(0, 1).all()
    assert (per_run["pinball_95"] > 0).all()

    assert list(summary["head"]) == ["dist", "dist", "gaussian", "gaussian", "l1", "l1"] and (summary["n_seeds"] == 2).all()
    g = per_run[(per_run["head"] == "gaussian") & (per_run["arm"] == "1x")]["crps"]
    s = summary[(summary["head"] == "gaussian") & (summary["arm"] == "1x")].iloc[0]
    assert s["crps_mean"] == pytest.approx(g.mean()) and s["crps_sd"] == pytest.approx(g.std(ddof=1))

    arms = pairwise[(pairwise["comparison"] == "arms") & (pairwise["metric"] == "crps")]
    assert len(arms) == 3 and set(arms["a"]) == {"1x"} and set(arms["b"]) == {"4x"}
    d = arms[arms["within"] == "dist"].iloc[0]
    means = summary.set_index(["head", "arm"])["crps_mean"]
    assert d["diff"] == pytest.approx(means["dist", "1x"] - means["dist", "4x"]) and d["ci_lo"] <= d["diff"] <= d["ci_hi"]
    assert d["n_seeds_a"] == 2 and d["n_prompts"] == 80
    heads = pairwise[(pairwise["comparison"] == "heads") & (pairwise["metric"] == "pinball_90")]
    assert len(heads) == 6 and set(heads["within"]) == {"1x", "4x"}

    hist = pd.read_csv(out / "val_history.csv")
    assert {"head", "arm", "seed", "epoch", "val_crps"} <= set(hist.columns) and hist["epoch"].max() <= 3
    text = (out / "summary.md").read_text()
    assert text.count("\n") == 8 and "| dist | 1x | 2 |" in text
    assert json.loads((out / "study_meta.json").read_text())["n_test_prompts"] == 80


def test_analyze_merges_a_separately_trained_baseline(study, tmp_path):
    other = tmp_path / "tie_runs"
    for spec in launcher.build_specs({**study["request"], "heads": ["tie"], "arms": ["4x"]}):
        argv = launcher.train_argv({**spec, "encoder": str(study["root"] / "enc"), "learning_rate": 2e-3},
                                   study["root"] / "arms" / spec["arm"], other)
        train.main(argv + ["--device", "cpu", "--bench_bs1", "0"])
    res = A.analyze([study["runs"], other], tmp_path / "out", n_boot=100)
    per_run, pairwise = res["per_run"], res["pairwise"]
    tie = per_run[per_run["head"] == "tie"]
    assert len(per_run) == 14 and list(tie["run"]) == ["tie-4x-s0", "tie-4x-s1"] and (tie["kind"] == "logt").all()
    assert tie["below_q90"].between(0, 1).all() and (tie["pinball_90"] > 0).all()
    assert list(res["summary"]["head"].unique()) == ["dist", "gaussian", "tie", "l1"]
    heads = pairwise[(pairwise["comparison"] == "heads") & (pairwise["metric"] == "crps") & (pairwise["within"] == "4x")]
    assert {(a, b) for a, b in zip(heads["a"], heads["b"])} >= {("dist", "tie"), ("gaussian", "tie"), ("tie", "l1")}
    assert not ((pairwise["comparison"] == "arms") & (pairwise["within"] == "tie")).any()  # tie has one arm here
    with pytest.raises(ValueError, match="exists in both"):
        A.analyze([study["runs"], study["runs"]], tmp_path / "dup", n_boot=10)


def test_analyze_rejects_runs_scored_on_different_rows(study, tmp_path):
    import shutil

    runs = tmp_path / "runs"
    for name in ("dist-1x-s0", "dist-4x-s0"):
        shutil.copytree(study["runs"] / name, runs / name)
    pred = pd.read_parquet(runs / "dist-4x-s0" / "test.parquet").iloc[::-1].reset_index(drop=True)
    pred.to_parquet(runs / "dist-4x-s0" / "test.parquet", index=False)
    np.save(runs / "dist-4x-s0" / "test_probs.npy", np.load(runs / "dist-4x-s0" / "test_probs.npy")[::-1])
    with pytest.raises(ValueError, match="different test rows"):
        A.analyze(runs, tmp_path / "out", n_boot=50)


def test_study_coordinator_records_progress_and_failures(tmp_path, monkeypatch, study):
    specs = study["specs"][:3]

    class Volume:
        def reload(self):
            pass

        def commit(self):
            pass

    class Call:
        def __init__(self, name, fail=False):
            self.object_id, self.fail = name, fail

        def get(self):
            if self.fail:
                raise RuntimeError("boom")
            return {"analysis": "/data/arm_studies/unit/analysis", "runs": 2}

    monkeypatch.setattr(launcher, "ROOT", tmp_path)
    monkeypatch.setattr(launcher, "volume", Volume())
    monkeypatch.setattr(launcher.run_remote, "spawn", lambda spec, *a: Call(spec["run_id"], fail=spec["run_id"] == "dist-1x-s1"))
    monkeypatch.setattr(launcher.analyze_remote, "spawn", lambda study, cap, include: Call("analysis"))
    status = launcher.study_remote.local(specs, "unit", "arms", {"source_sha256": "abc"})
    assert status["state"] == "completed_with_failures" and status["finished"] == ["dist-1x-s0", "dist-4x-s0"]
    assert list(status["failures"]) == ["dist-1x-s1"] and "boom" in status["failures"]["dist-1x-s1"]
    saved = json.loads((tmp_path / "arm_studies/unit/status.json").read_text())
    assert saved["state"] == status["state"] and saved["analysis"].endswith("analysis")

    monkeypatch.setattr(launcher.run_remote, "spawn", lambda spec, *a: Call(spec["run_id"], fail=True))
    with pytest.raises(RuntimeError, match="every run failed"):
        launcher.study_remote.local(specs, "unit2", "arms", {"source_sha256": "abc"})
    assert json.loads((tmp_path / "arm_studies/unit2/status.json").read_text())["state"] == "failed"


def test_run_remote_trains_scores_and_resumes(tmp_path, monkeypatch, study):
    import shutil

    class Volume:
        commits = 0

        def reload(self):
            pass

        def commit(self):
            Volume.commits += 1

    shutil.copytree(study["root"] / "arms", tmp_path / "arms")
    sha = {arm: {s: "x" for s in ("train", "val", "test")} for arm in ("arm_1x", "arm_4x")}
    monkeypatch.setattr(launcher, "ROOT", tmp_path)
    monkeypatch.setattr(launcher, "volume", Volume())
    monkeypatch.setattr(launcher, "_verify_data", lambda arms_dir, arm: {"cap": 2048, "output_sha256": sha})
    spec = {**study["specs"][2], "encoder": str(study["root"] / "enc"), "learning_rate": 2e-3, "epochs": 2}
    assert spec["run_id"] == "dist-4x-s0"
    source = {"git_revision": "abc", "source_sha256": "def"}

    result = launcher.run_remote.local(spec, "unit", "arms", source)
    run_dir = tmp_path / "arm_runs/unit/dist-4x-s0"
    assert result["state"] == "evaluated" and result["selection"]["selected_epoch"] in (1, 2)
    assert json.loads((run_dir / "status.json").read_text())["state"] == "evaluated"
    assert json.loads((run_dir / "provenance.json").read_text())["source"] == source
    for split, n in (("val", 240), ("test", 480)):
        metrics = pd.read_csv(run_dir / f"eval_{split}" / "metrics.csv")
        assert metrics.loc[0, "kind"] == "dist" and metrics.loc[0, "n"] == n and metrics.loc[0, "crps"] > 0
    assert (run_dir / "model.pt").exists() and (run_dir / "test_probs.npy").exists() and Volume.commits >= 2

    stamp = (run_dir / "meta.json").stat().st_mtime_ns
    assert launcher.run_remote.local(spec, "unit", "arms", source)["skipped"] is True  # finished runs are kept
    assert (run_dir / "meta.json").stat().st_mtime_ns == stamp
    with pytest.raises(ValueError, match="different configuration"):
        launcher.run_remote.local({**spec, "patience": 5}, "unit", "arms", source)

    (run_dir / "status.json").write_text(json.dumps({"state": "running"}))  # an interrupted attempt is redone
    (run_dir / "leftover.txt").write_text("stale")
    assert launcher.run_remote.local(spec, "unit", "arms", source)["state"] == "evaluated"
    assert not (run_dir / "leftover.txt").exists()

    gauss = {**spec, "head": "gaussian", "run_id": "gaussian-4x-s0"}  # per-epoch snapshots stay off the Volume
    assert launcher.run_remote.local(gauss, "unit", "arms", source)["state"] == "evaluated"
    gauss_dir = tmp_path / "arm_runs/unit/gaussian-4x-s0"
    assert (gauss_dir / "test.parquet").exists() and (gauss_dir / "val_history.csv").exists()
    assert not (gauss_dir / "epochs").exists() and not (gauss_dir / "model.pt").exists()

    with pytest.raises(SystemExit):  # failures are recorded before they propagate
        launcher.run_remote.local({**spec, "run_id": "dist-4x-s9", "head": "no-such-head"}, "unit", "arms", source)
    failed = json.loads((tmp_path / "arm_runs/unit/dist-4x-s9/status.json").read_text())
    assert failed["state"] == "failed" and failed["error"]


def test_ranking_head_selects_by_validation_tau_and_is_not_scored(tmp_path, monkeypatch, study):
    import shutil

    class Volume:
        def reload(self):
            pass

        def commit(self):
            pass

    class Call:
        object_id = "call"

        def get(self):
            return {}

    request = {**study["request"], "heads": ["listmle"], "arms": ["1x"], "seeds": [0]}
    spec = launcher.build_specs(request)[0]
    argv = launcher.train_argv(spec, "data", "out")
    assert spec["run_id"] == "listmle-1x-s0" and argv[argv.index("--select_best") + 1] == "val_tau"
    dist_argv = launcher.train_argv(study["specs"][0], "data", "out")
    assert dist_argv[dist_argv.index("--select_best") + 1] == "val_crps"

    shutil.copytree(study["root"] / "arms", tmp_path / "arms")
    sha = {arm: {s: "x" for s in ("train", "val", "test")} for arm in ("arm_1x", "arm_4x")}
    monkeypatch.setattr(launcher, "ROOT", tmp_path)
    monkeypatch.setattr(launcher, "volume", Volume())
    monkeypatch.setattr(launcher, "_verify_data", lambda arms_dir, arm: {"cap": 2048, "output_sha256": sha})
    spec = {**spec, "encoder": str(study["root"] / "enc"), "learning_rate": 2e-3, "epochs": 2}
    result = launcher.run_remote.local(spec, "rank", "arms", {"source_sha256": "abc"})
    run_dir = tmp_path / "arm_runs/rank/listmle-1x-s0"
    assert result["state"] == "evaluated" and result["selection"]["criterion"] == "val_tau"
    assert "score" in pd.read_parquet(run_dir / "test.parquet").columns and not (run_dir / "eval_test").exists()

    # a study with nothing to score finishes without the comparison step
    monkeypatch.setattr(launcher.run_remote, "spawn", lambda spec, *a: Call())
    monkeypatch.setattr(launcher.analyze_remote, "spawn", lambda *a: pytest.fail("no analysis for ranking heads"))
    status = launcher.study_remote.local([spec], "rank", "arms", {"source_sha256": "abc"})
    assert status["state"] == "completed" and status["finished"] == ["listmle-1x-s0"] and "analysis" not in status


def test_diagnostics_tables(study, tmp_path, monkeypatch):
    out = A.diagnostics(study["runs"], study["root"] / "arms", tmp_path / "diag", cap=2048, n_bins=64)
    loss = pd.read_csv(tmp_path / "diag" / "train_loss.csv")
    assert len(loss) == len(out["train_loss"]) and set(loss["head"]) == {"dist", "l1", "gaussian"}
    one = loss[(loss["head"] == "dist") & (loss["arm"] == "4x") & (loss["seed"] == 1)]
    log = pd.read_csv(study["runs"] / "dist-4x-s1" / "train_log.csv")
    assert one["epoch"].tolist() == list(range(1, len(one) + 1)) and len(one) <= 3
    assert one["train_loss"].iloc[0] == pytest.approx(log.loc[log["epoch"] <= 1, "loss"].mean())
    lengths = pd.read_csv(tmp_path / "diag" / "lengths.csv")
    assert set(lengths["split"]) == {"train_1x", "train_4x", "val", "test"}
    assert lengths.groupby("split")["count"].sum().to_dict() == {"train_1x": 240, "train_4x": 240, "val": 240, "test": 480}
    assert lengths.groupby("split").size().eq(64).all()
    stats = pd.read_csv(tmp_path / "diag" / "length_stats.csv").set_index("split")
    assert stats.loc["train_1x", "n_prompts"] == 240 and stats.loc["train_4x", "n_prompts"] == 60
    assert stats.loc["test", "responses_per_prompt"] == 6
    assert stats.loc["test", "median"] == pytest.approx(study["test"]["resp_len"].median())

    class Volume:
        def reload(self):
            pass

        def commit(self):
            pass

    monkeypatch.setattr(launcher, "ROOT", study["root"])
    monkeypatch.setattr(launcher, "volume", Volume())
    (study["root"] / "arm_runs").mkdir(exist_ok=True)
    if not (study["root"] / "arm_runs" / "unit").exists():
        (study["root"] / "arm_runs" / "unit").symlink_to(study["runs"])
    result = launcher.diagnose_remote.local("unit", 2048, (), "arms")
    assert (study["root"] / "arm_studies/unit/diagnostics/lengths.csv").is_file() and result["runs"] == 12
    path = tmp_path / "request.json"
    path.write_text(json.dumps({**study["request"], "action": "diagnose"}))
    assert launcher.load_request(path)["action"] == "diagnose"


def test_study_coordinator_waits_for_arms_that_are_still_being_built(tmp_path, monkeypatch, study):
    specs, events = study["specs"][:2], []

    class Volume:
        reloads = 0

        def reload(self):
            Volume.reloads += 1
            if Volume.reloads == 3:  # the arms land on the Volume while the coordinator waits
                (tmp_path / "late").mkdir()
                (tmp_path / "late" / "cap_report.json").write_text("{}")

        def commit(self):
            pass

    class Call:
        def __init__(self, name):
            self.object_id = name

        def get(self):
            return {"analysis": "/data/arm_studies/unit/analysis", "runs": 2}

    def spawn(spec, *a):
        events.append((spec["run_id"], (tmp_path / "late" / "cap_report.json").exists()))
        return Call(spec["run_id"])

    monkeypatch.setattr(launcher, "ROOT", tmp_path)
    monkeypatch.setattr(launcher, "volume", Volume())
    monkeypatch.setattr(launcher, "WAIT_POLL_S", 0.0)
    monkeypatch.setattr(launcher.run_remote, "spawn", spawn)
    monkeypatch.setattr(launcher.analyze_remote, "spawn", lambda study, cap, include: Call("analysis"))
    status = launcher.study_remote.local(specs, "wait", "late", {"source_sha256": "abc"}, (), 1.0)
    assert status["state"] == "completed" and events == [(s["run_id"], True) for s in specs]

    with pytest.raises(FileNotFoundError, match="never"):
        launcher.study_remote.local(specs, "wait2", "never", {"source_sha256": "abc"}, (), 1e-9)
    assert json.loads((tmp_path / "arm_studies/wait2/status.json").read_text())["state"] == "failed" and len(events) == 2

    path = tmp_path / "request.json"
    path.write_text(json.dumps({**study["request"], "wait_hours": 6}))
    assert launcher.load_request(path)["wait_hours"] == 6
    path.write_text(json.dumps(study["request"]))
    assert launcher.load_request(path)["wait_hours"] == 0
    path.write_text(json.dumps({**study["request"], "wait_hours": -1}))
    with pytest.raises(ValueError, match="wait_hours"):
        launcher.load_request(path)


def test_analysis_can_wait_for_studies_that_are_still_running(tmp_path, monkeypatch):
    done = []

    class Volume:
        def reload(self):
            for name in ("main", "extra"):
                (tmp_path / "arm_studies" / name).mkdir(parents=True, exist_ok=True)
                (tmp_path / "arm_studies" / name / "status.json").write_text(json.dumps({"state": "completed"}))

        def commit(self):
            pass

    monkeypatch.setattr(launcher, "ROOT", tmp_path)
    monkeypatch.setattr(launcher, "volume", Volume())
    monkeypatch.setattr(launcher, "WAIT_POLL_S", 0.0)
    monkeypatch.setattr(launcher.analyze_remote, "remote", lambda study, cap, include: done.append((study, cap, include)) or {"runs": 30})
    assert launcher.analyze_later_remote.local("main", 2048, ("extra",), 1.0) == {"runs": 30}
    assert done == [("main", 2048, ("extra",))]


def test_overrides_change_named_training_settings_for_one_study(tmp_path, study):
    request = {**study["request"], "heads": ["dist"], "arms": ["1x"], "seeds": [0],
               "overrides": {"dropout": 0.3, "encoder_dropout": 0.3}}
    spec = launcher.build_specs(request)[0]
    plain = launcher.build_specs({**request, "overrides": {}})[0]
    assert spec["dropout"] == 0.3 and spec["encoder_dropout"] == 0.3 and spec["run_id"] == "dist-1x-s0"
    assert {k for k in spec if spec[k] != plain.get(k)} == {"dropout", "encoder_dropout"} and "encoder_dropout" not in plain
    argv = launcher.train_argv(spec, "data", "out")
    assert argv[argv.index("--dropout") + 1] == "0.3" and argv[argv.index("--encoder_dropout") + 1] == "0.3"
    assert "--encoder_dropout" not in launcher.train_argv(plain, "data", "out")
    lr = launcher.build_specs({**request, "overrides": {"learning_rate": 1e-5}})[0]
    assert launcher.train_argv(lr, "data", "out")[launcher.train_argv(lr, "data", "out").index("--lr") + 1] == "1e-05"
    for bad in ({"encoder": "bert-base"}, {"dropout": 1.5}, {"dropout": "high"}, {"cap": 4096}):
        with pytest.raises(ValueError, match="overrides"):
            launcher.build_specs({**request, "overrides": bad})
    path = tmp_path / "request.json"
    path.write_text(json.dumps(study["request"]))
    assert launcher.load_request(path)["overrides"] == {}
    path.write_text(json.dumps({**study["request"], "overrides": {"dropout": 0.2}}))
    assert launcher.load_request(path)["overrides"] == {"dropout": 0.2}
