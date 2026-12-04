"""Exact-observation log-normal math, training lifecycle and manual-only Modal study."""
from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from scipy.integrate import quad
from scipy.stats import lognorm

from lenrank import arms_study as A
from lenrank import eval_dist as E
from lenrank import lognormal as N
from lenrank import train
from lenrank.predict_parametric import predict_split
from lenrank.testing_utils import build_tiny_encoder, make_fake_processed


def test_nll_matches_token_density_and_has_finite_gradients():
    raw = torch.tensor([[2.0, -0.5], [7.0, -3.0]], requires_grad=True)
    y = torch.tensor([10.0, 2048.0])
    mu, sigma = N.parameters(raw).detach().numpy().T
    expected = -lognorm.logpdf(y.numpy(), s=sigma, scale=np.exp(mu)) - 0.5 * np.log(2 * np.pi)
    value = N.nll_torch(raw, y)
    assert value.item() == pytest.approx(expected.mean(), rel=2e-6)
    assert N.nll(mu, sigma, y.numpy()) == pytest.approx(value.item(), rel=2e-6)
    value.backward()
    assert torch.isfinite(raw.grad).all()
    narrow = torch.tensor([[7.0, -100.0]], requires_grad=True)
    N.nll_torch(narrow, y[:1]).backward()
    assert torch.isfinite(narrow.grad).all()


def test_moments_quantiles_and_full_support_crps():
    mu, sigma, y = np.log([10.0, 3500.0, 50.0]), np.array([0.3, 0.6, 0.001]), np.array([12.0, 2048.0, 50.0])
    dist = lognorm(s=sigma, scale=np.exp(mu))
    np.testing.assert_allclose(N.mean(mu, sigma), dist.mean())
    np.testing.assert_allclose(N.quantiles(mu, sigma, [0.05, 0.5, 0.95]),
                               lognorm.ppf([0.05, 0.5, 0.95], sigma[:, None], scale=np.exp(mu[:, None])))
    got = N.crps(mu, sigma, y)
    for i in range(len(y)):
        d = lognorm(s=sigma[i], scale=np.exp(mu[i]))
        expected = quad(lambda x: d.cdf(x) ** 2, 0, y[i], epsabs=1e-8)[0]
        # A finite, extremely high quantile makes narrow distributions resolvable by quadrature.
        upper = max(y[i], d.ppf(1 - 1e-12))
        expected += quad(lambda x: d.sf(x) ** 2, y[i], upper, epsabs=1e-8)[0]
        assert got[i] == pytest.approx(expected, rel=1e-7, abs=1e-7)
    assert N.mean(mu, sigma)[1] > 2048
    assert N.quantiles(mu, sigma, [0.95])[1, 0] > 2048


def test_capped_crps_matches_integrals_and_respects_explicit_flags():
    mu, sigma = np.log([2.0, 80.0, 4000.0, 100.0]), np.array([0.35, 0.25, 0.4, 0.2])
    y, cens = np.array([1.0, 100.0, 2048.0, 120.0]), np.array([False, False, True, True])
    scores = N.crps(mu, sigma, y, cap=2048, censored=cens)
    for i in range(len(y)):
        d = lognorm(s=sigma[i], scale=np.exp(mu[i]))
        upper = 2048 if cens[i] else y[i]
        expected = quad(lambda x: d.cdf(x)**2, 1, upper, epsabs=1e-8)[0]
        if not cens[i]:
            expected += quad(lambda x: d.sf(x)**2, upper, 2048, epsabs=1e-8)[0]
        assert scores[i] == pytest.approx(expected, abs=0.001)
    unflagged = N.crps(mu, sigma, y, cap=2048)
    assert scores[3] > unflagged[3] + 1000
    assert scores[2] == unflagged[2] < N.crps(mu, sigma, y)[2]
    np.testing.assert_allclose(N.coverage(mu, sigma, y, [0.9], cap=2048, censored=cens), [0.5])
    narrow = lognorm(s=0.001, scale=50)
    expected = quad(lambda x: narrow.cdf(x)**2, 49, 50, epsabs=1e-10)[0]
    expected += quad(lambda x: narrow.sf(x)**2, 50, 51, epsabs=1e-10)[0]
    assert N.crps([np.log(50)], [0.001], [50], cap=2048, grid_size=65536)[0] == pytest.approx(expected, abs=1e-4)


@pytest.mark.parametrize("bad", [0.0, -1.0, np.nan, np.inf])
def test_invalid_observations_are_rejected(bad):
    with pytest.raises(ValueError, match="finite.*positive"):
        N.nll([1], [1], [bad])
    with pytest.raises(ValueError, match="finite.*positive"):
        N.nll_torch(torch.zeros((1, 2)), torch.tensor([bad]))


def test_invalid_parameters_and_overflow_are_not_hidden():
    with pytest.raises(ValueError):
        N.parameters(torch.zeros((1, 2)), sigma_floor=0)
    with pytest.raises(ValueError):
        N.quantiles([1], [1], [np.nan])
    with pytest.raises(ValueError):
        N.nll([1], [0], [1])
    with pytest.raises(FloatingPointError):
        N.mean([1000], [1])
    with pytest.raises(FloatingPointError):
        N.quantiles([1000], [1], [0.95])


def test_cap_flags_do_not_change_exact_metrics_or_tail_scores():
    mu, sigma = np.log([4000.0, 80.0]), np.array([0.4, 0.2])
    y = np.array([2048.0, 100.0])
    df = pd.DataFrame({"conversation_id": ["a", "b"], "prompt_hash": ["a", "b"], "resp_len": y,
                       "score": N.mean(mu, sigma), "censored": [False, False],
                       **N.prediction_columns(mu, sigma)})
    run = {"run": "lognormal-20x-s0", "kind": "lognormal", "df": df}
    before, table = A.score_run(run, 2048)
    after, table_after = A.score_run({**run, "df": df.assign(censored=True)}, 2048)
    for name in ("crps", "nll", "coverage_50", "coverage_90", "pinball_90", "below_q90", "kendall_tau_b"):
        assert before[name] == after[name]
    pd.testing.assert_frame_equal(table, table_after)
    assert before["nll"] == pytest.approx(N.nll(mu, sigma, y))
    q = A.quantile_predictions(run, 2048)
    assert q[0, 2] > 2048
    assert before["pinball_95"] == pytest.approx(A.pinball(y, q[:, 2], 0.95).mean())
    with pytest.raises(ValueError, match="full-support"):
        E.require_compatible_policies([run, {"kind": "gaussian"}])
    capped = {**run, "meta": {"evaluation_policy": N.CAP_POLICY, "cap": 2048}}
    capped_row, _ = A.score_run(capped, 2048)
    assert E.require_compatible_policies([capped, {"kind": "gaussian"}]) == N.CAP_POLICY
    assert capped_row["crps"] == pytest.approx(N.crps(mu, sigma, y, cap=2048).mean())
    assert capped_row["crps"] < before["crps"]
    assert capped_row["nll"] == before["nll"]
    assert A.quantile_predictions(capped, 2048).max() == 2048


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    root = tmp_path_factory.mktemp("lognormal")
    enc = build_tiny_encoder(root / "encoder")
    data = root / "data"
    data.mkdir()
    df = make_fake_processed(60, models_=("qwen2.5-1.5b-instruct",), seed=3)
    df["sample_idx"] = 0
    df["censored"] = False
    df.loc[0, ["resp_len", "censored"]] = [2048, True]
    df.loc[40, ["resp_len", "censored"]] = [2048, True]
    for split, frame in (("train", df[:40]), ("val", df[40:50]), ("test", df[50:])):
        frame.to_parquet(data / f"{split}.parquet", index=False)
    common = ["--data_dir", str(data), "--encoder", str(enc), "--loss", "lognormal",
              "--out_dir", str(root / "preds"), "--batch_size", "8", "--epochs", "3",
              "--device", "cpu", "--bench_bs1", "0", "--save_model", "--select_best", "val_crps", "--no_progress"]
    baseline = train.main(common + ["--run_name", "lognormal-1x-s0"])
    args = common + ["--run_name", "lognormal-4x-s0"]
    run = root / "preds" / "lognormal-4x-s0"
    checkpoint = run / "training_checkpoint.pt"

    def interrupt(epoch):
        if epoch == 1:
            assert checkpoint.exists() and (run / "epochs/epoch-0001/model.pt").exists()
            raise RuntimeError("interrupted after committed epoch")

    with pytest.raises(RuntimeError, match="interrupted after"):
        train.main(args, checkpoint_path=checkpoint, on_epoch_complete=interrupt)
    first_epoch = (run / "epochs/epoch-0001/model.pt").read_bytes()
    result = train.main(args, checkpoint_path=checkpoint, resume=True)
    assert (run / "epochs/epoch-0001/model.pt").read_bytes() == first_epoch
    return {"root": root, "data": data, "encoder": enc, "baseline": baseline, "resumed": result}


def test_training_selection_resume_and_saved_model_inference(trained):
    root = trained["root"]
    baseline = pd.read_parquet(Path(trained["baseline"]["run_dir"]) / "val.parquet")
    run = Path(trained["resumed"]["run_dir"])
    resumed = pd.read_parquet(run / "val.parquet")
    np.testing.assert_array_equal(baseline["pred_lognormal_mu"], resumed["pred_lognormal_mu"])
    np.testing.assert_array_equal(baseline["pred_lognormal_sigma"], resumed["pred_lognormal_sigma"])
    assert "pred_sigma" not in resumed and "sample_idx" in resumed
    hist = pd.read_csv(run / "val_history.csv")
    meta = trained["resumed"]["meta"]
    assert meta["evaluation_policy"] == N.POLICY and meta["selection"]["epochs_run"] == 3
    assert meta["selection"]["selected_epoch"] == hist["val_crps"].argmin() + 1
    train_y = pd.read_parquet(trained["data"] / "train.parquet")["resp_len"]
    assert meta["lognormal_prior"]["mu"] == pytest.approx(np.log(train_y).mean())
    snapshot = run / "epochs" / f"epoch-{meta['selection']['selected_epoch']:04d}"
    reproduced = pd.read_parquet(predict_split(snapshot, trained["data"], "val", device="cpu"))
    np.testing.assert_array_equal(resumed["score"], reproduced["score"])
    with pytest.raises(FileExistsError):
        predict_split(snapshot, trained["data"], "val", device="cpu")
    copy = root / "inference"
    copy.mkdir()
    shutil.copyfile(run / "model.pt", copy / "model.pt")
    predicted = pd.read_parquet(predict_split(copy, trained["data"], "test", device="cpu"))
    expected = pd.read_parquet(run / "test.parquet")
    np.testing.assert_array_equal(predicted["pred_lognormal_mu"], expected["pred_lognormal_mu"])
    np.testing.assert_allclose(predicted["score"], N.mean(predicted.pred_lognormal_mu, predicted.pred_lognormal_sigma))


def test_evaluation_and_arm_aggregation(trained, tmp_path):
    runs = trained["root"] / "preds"
    metrics = E.main(["--preds_dir", str(runs), "--runs", "lognormal-1x-s0",
                      "--out_dir", str(tmp_path / "eval")])
    assert metrics.loc[0, "kind"] == "lognormal" and metrics.loc[0, "evaluation_policy"] == N.POLICY
    result = A.analyze(runs, tmp_path / "analysis", n_boot=20)
    assert len(result["per_run"]) == 2 and len(result["pairwise"]) == 3
    assert result["summary"]["nll_mean"].notna().all()
    assert json.loads((tmp_path / "analysis/study_meta.json").read_text())["evaluation_policy"] == N.POLICY
    mixed = tmp_path / "mixed"
    shutil.copytree(runs / "lognormal-1x-s0", mixed / "lognormal-1x-s0")
    other = mixed / "l1-1x-s0"
    other.mkdir()
    df = pd.read_parquet(runs / "lognormal-1x-s0/test.parquet")
    df = df.drop(columns=["pred_lognormal_mu", "pred_lognormal_sigma"])
    df["pred_len"] = df["score"]
    df.to_parquet(other / "test.parquet", index=False)
    (other / "meta.json").write_text(json.dumps({"loss": "l1"}))
    with pytest.raises(ValueError, match="full-support"):
        A.analyze(mixed, tmp_path / "rejected", n_boot=20)


def test_capped_training_selects_capped_crps_and_preserves_model_inference(trained, tmp_path):
    preds = tmp_path / "preds"
    args = ["--data_dir", str(trained["data"]), "--encoder", str(trained["encoder"]),
            "--loss", "lognormal", "--lognormal_eval_policy", N.CAP_POLICY,
            "--out_dir", str(preds), "--batch_size", "8", "--epochs", "3",
            "--device", "cpu", "--bench_bs1", "0", "--save_model", "--select_best", "val_crps", "--no_progress"]
    result = train.main(args + ["--run_name", "lognormal-1x-s0"])
    train.main(args + ["--run_name", "lognormal-4x-s0"])
    run = Path(result["run_dir"])
    hist = pd.read_csv(run / "val_history.csv")
    assert result["meta"]["evaluation_policy"] == N.CAP_POLICY
    assert result["meta"]["selection"]["selected_epoch"] == hist["val_crps"].argmin() + 1
    exact = torch.load(Path(trained["baseline"]["run_dir"]) / "epochs/epoch-0001/model.pt",
                       map_location="cpu", weights_only=False)["state_dict"]
    capped = torch.load(run / "epochs/epoch-0001/model.pt", map_location="cpu", weights_only=False)["state_dict"]
    for name in exact:
        torch.testing.assert_close(capped[name], exact[name], rtol=0, atol=0)
    for i in range(1, 4):
        snapshot = run / "epochs" / f"epoch-{i:04d}"
        df = pd.read_parquet(predict_split(snapshot, trained["data"], "val", device="cpu"))
        mu, sigma, y = df.pred_lognormal_mu, df.pred_lognormal_sigma, df.resp_len
        assert hist.loc[i - 1, "val_crps"] == pytest.approx(N.crps(mu, sigma, y, cap=2048, censored=df.censored).mean())
        assert hist.loc[i - 1, "val_nll"] == pytest.approx(N.nll(mu, sigma, y))
        np.testing.assert_allclose(df.score, N.mean(mu, sigma))
    selected = E.load_run(preds, run.name, "val", None, None, 2048)
    row, _ = E.evaluate_run(selected, 2048, E.DEFAULT_LEVELS)
    assert row["crps"] == pytest.approx(hist.val_crps.min())
    with pytest.raises(ValueError, match="saved cap"):
        E.load_run(preds, run.name, "val", None, None, 1024)
    analysis = A.analyze(preds, tmp_path / "analysis", n_boot=20)
    assert analysis["summary"].nll_mean.notna().all()
    assert json.loads((tmp_path / "analysis/study_meta.json").read_text())["evaluation_policy"] == N.CAP_POLICY


@pytest.mark.parametrize("request_path", ["experiments/lognormal_arms_launch.json", "experiments/lognormal_arms_v2_launch.json"])
def test_manual_launcher_defaults_to_no_submission(monkeypatch, capsys, request_path):
    pytest.importorskip("modal")
    from scripts import modal_lognormal_study as M

    def forbidden(*args, **kwargs):
        raise AssertionError("unexpected Modal submission")

    monkeypatch.setattr(M.app, "run", forbidden)
    monkeypatch.setattr(M.study_remote, "spawn", forbidden)
    result = M.launch(["--request", request_path])
    capsys.readouterr()
    assert result["submitted"] is False
    specs = result["specs"]
    assert len(specs) == 9 and len({s["run_id"] for s in specs}) == 9
    assert {s["seed"] for s in specs} == {0, 1, 2}
    assert {s["arm"] for s in specs} == {"arm_1x", "arm_4x", "arm_20x"}
    for spec in specs:
        assert spec["epochs"] == spec["patience"] == 10 and spec["max_train"] is None
        assert spec["evaluation_policy"] == result["request"].get("evaluation_policy", N.POLICY)
        assert spec["gpu"] == result["request"].get("gpu", "T4") and spec["retain_checkpoints"]
        for key, value in M.base.TRAINING.items():
            assert spec[key] == value
    source, snapshot = M.source_bundle(request_path)
    assert source["source_sha256"] == hashlib.sha256(snapshot).hexdigest()
    with pytest.raises(ValueError, match="only lognormal"):
        M.build_specs({**result["request"], "heads": ["lognormal", "capped_lognormal"]})


@pytest.mark.parametrize("request_path", ["experiments/lognormal_arms_launch.json", "experiments/lognormal_arms_v2_launch.json"])
def test_remote_worker_preserves_checkpoints_and_verifies_pinned_data(trained, tmp_path, monkeypatch, request_path):
    pytest.importorskip("modal")
    from scripts import modal_lognormal_study as M
    from lenrank.gen.prepare_experiment import _sha256

    class Volume:
        def reload(self):
            pass

        def commit(self):
            pass

    arm = "arm_1x"
    request = M.load_request(request_path)
    data = tmp_path / request["arms_name"] / arm
    shutil.copytree(trained["data"], data)
    hashes = {s: _sha256(data / f"{s}.parquet") for s in ("train", "val", "test")}
    (data.parent / "cap_report.json").write_text(json.dumps({"cap": 2048, "output_sha256": {arm: hashes}}))
    expected = {"train": {arm: hashes["train"]}, "val": hashes["val"], "test": hashes["test"]}
    assert M.verify_data(data.parent, arm, expected)["cap"] == 2048
    with pytest.raises(ValueError, match="pinned experiment"):
        M.verify_data(data.parent, arm, {**expected, "test": "0" * 64})
    monkeypatch.setattr(M, "ROOT", tmp_path)
    monkeypatch.setattr(M, "volume", Volume())
    original_argv = M.base.train_argv
    monkeypatch.setattr(M.base, "train_argv", lambda *a: original_argv(*a) + ["--device", "cpu", "--bench_bs1", "0"])
    spec = {**M.build_specs(request)[0], "encoder": str(trained["encoder"]), "epochs": 2}
    source = {"source_sha256": "test"}
    result = M.run_remote.local(spec, request["study"], request["arms_name"], source, expected)
    assert result["state"] == "evaluated" and result["completed_epochs"] == 2
    run = tmp_path / "arm_runs" / request["study"] / spec["run_id"]
    assert (run / "model.pt").exists() and (run / "training_checkpoint.pt").exists()
    assert len(list((run / "epochs").glob("*/model.pt"))) == 2
    assert json.loads((run / "meta.json").read_text())["evaluation_policy"] == spec["evaluation_policy"]
    original = (run / "epochs/epoch-0001/model.pt").read_bytes()
    assert M.run_remote.local(spec, request["study"], request["arms_name"], source, expected)["skipped"]
    (run / "status.json").write_text(json.dumps({"state": "failed"}))
    assert M.run_remote.local(spec, request["study"], request["arms_name"], source, expected)["state"] == "evaluated"
    assert (run / "epochs/epoch-0001/model.pt").read_bytes() == original
    with pytest.raises(ValueError, match="refusing to overwrite"):
        M.run_remote.local(spec, request["study"], request["arms_name"], {"source_sha256": "changed"}, expected)


@pytest.mark.parametrize("request_path", ["experiments/lognormal_arms_launch.json", "experiments/lognormal_arms_v2_launch.json"])
def test_study_coordinator_submits_exact_grid_and_records_failures(tmp_path, monkeypatch, request_path):
    pytest.importorskip("modal")
    from scripts import modal_lognormal_study as M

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
                raise RuntimeError("simulated worker failure")
            return {"analysis": "analysis", "runs": 9}

    request = M.load_request(request_path)
    specs = M.build_specs(request)
    monkeypatch.setattr(M, "ROOT", tmp_path)
    monkeypatch.setattr(M, "volume", Volume())
    monkeypatch.setattr(M, "verify_data", lambda *a: {})
    options = []

    def with_options(**kwargs):
        options.append(kwargs)
        return M.run_remote

    monkeypatch.setattr(M.run_remote, "with_options", with_options)
    monkeypatch.setattr(M.run_remote, "spawn", lambda spec, *a: Call(spec["run_id"]))
    monkeypatch.setattr(M.analyze_remote, "spawn", lambda *a: Call("analysis"))
    status = M.study_remote.local(request, specs, {"source_sha256": "x"}, b"snapshot")
    assert status["state"] == "completed" and len(status["function_calls"]) == len(status["finished"]) == 9
    assert not status["failures"]
    assert status["evaluation_policy"] == request.get("evaluation_policy", N.POLICY)
    if "gpu" in request:
        assert options == [{"gpu": request["gpu"], "timeout": 4 * 60 * 60}]
    else:
        assert not options
    monkeypatch.setattr(M.run_remote, "spawn", lambda spec, *a: Call(spec["run_id"], fail=spec["seed"] == 2))
    failed_request = {**request, "study": "lognormal-failed"}
    with pytest.raises(RuntimeError, match="3 of 9 runs failed"):
        M.study_remote.local(failed_request, specs, {"source_sha256": "x"}, b"snapshot")
    status = json.loads((tmp_path / "arm_studies/lognormal-failed/status.json").read_text())
    assert status["state"] == "failed" and len(status["failures"]) == 3 and len(status["finished"]) == 6

    def broken_storage(*args):
        raise OSError("snapshot storage unavailable")

    def forbidden(*args, **kwargs):
        raise AssertionError("reserved a GPU before preflight passed")

    monkeypatch.setattr(M, "verify_checkpoint_storage", broken_storage)
    monkeypatch.setattr(M.run_remote, "spawn", forbidden)
    with pytest.raises(OSError, match="storage unavailable"):
        M.study_remote.local({**request, "study": "lognormal-preflight"}, specs, {"source_sha256": "x"}, b"snapshot")
    status = json.loads((tmp_path / "arm_studies/lognormal-preflight/status.json").read_text())
    assert status["state"] == "failed" and "function_calls" not in status
