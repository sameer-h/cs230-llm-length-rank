"""Gaussian objective, evaluation and validation-only checkpoint behavior."""
import shutil

import numpy as np
import pandas as pd
import pytest
import torch
from scipy.stats import norm

from lenrank import gaussian, train
from lenrank import eval_dist
from lenrank.gen.prepare_experiment import cap_counts
from lenrank.gen import Stage
from lenrank.gen import prepare_experiment
from lenrank.predict_gaussian import predict_split
from lenrank.testing_utils import build_tiny_encoder, make_fake_processed


def test_constant_free_nll_and_gradients():
    raw = torch.tensor([[0.5, 0.0], [1.0, -3.0]], requires_grad=True)
    y = torch.tensor([4.0, 9.0])
    params = gaussian.parameters(raw, 10.0, 0.001)
    loss = gaussian.nll_torch(raw, y, 10.0, 0.001)
    mu, sigma = params.detach().numpy().T
    expected = -norm.logpdf(y.numpy(), loc=mu, scale=sigma) - 0.5 * np.log(2 * np.pi)
    assert loss.item() == pytest.approx(expected.mean(), rel=1e-6)
    assert gaussian.nll(mu, sigma, y.numpy()) == pytest.approx(loss.item(), rel=1e-6)
    loss.backward()
    assert torch.isfinite(raw.grad).all()
    extreme = torch.tensor([[0.0, -100.0], [0.0, 100.0]], requires_grad=True)
    value = gaussian.nll_torch(extreme, y, 10.0, 0.001)
    value.backward()
    assert torch.isfinite(value) and torch.isfinite(extreme.grad).all()


def test_gaussian_metrics_match_scipy():
    mu, sigma = np.array([4.0, 40.0]), np.array([2.0, 5.0])
    y = np.array([5.0, 20.0])
    np.testing.assert_allclose(gaussian.quantiles(mu, sigma, [0.05, 0.95]),
                               norm.ppf([0.05, 0.95], mu[:, None], sigma[:, None]))
    from scipy.integrate import quad
    got = gaussian.crps(mu, sigma, y, 50)
    for i in range(2):
        expected = quad(lambda x: norm.cdf(x, mu[i], sigma[i]) ** 2, 1, y[i])[0]
        expected += quad(lambda x: (norm.cdf(x, mu[i], sigma[i]) - 1) ** 2, y[i], 50)[0]
        assert got[i] == pytest.approx(expected, abs=1e-4)
    assert gaussian.coverage(mu, sigma, [5, 50], 50, [False, True], [0.9]).shape == (1,)


def test_epoch_model_never_replaces_different_weights(tmp_path):
    path = tmp_path / "epoch-0001" / "model.pt"
    payload = {"epoch": 1, "step": 5, "state_dict": {"weight": torch.tensor([1.0])}}
    train.save_epoch_model(path, payload)
    original = path.read_bytes()
    train.save_epoch_model(path, payload)
    assert path.read_bytes() == original
    with pytest.raises(FileExistsError, match="differs from existing snapshot"):
        train.save_epoch_model(path, {**payload, "state_dict": {"weight": torch.tensor([2.0])}})
    assert path.read_bytes() == original


def test_cap_counts_distinguish_early_censoring():
    rows = pd.DataFrame({"resp_len": [10, 2048, 2000], "finish_reason": ["stop", "length", "length"],
                         "censored": [False, True, True]})
    result = cap_counts(rows, 2048)
    assert result["token_limit_hits"] == 1
    assert result["finish_reason_length"] == 2
    assert result["censored_below_cap"] == 1


@pytest.mark.parametrize("broken", ["missing", "overlap"])
def test_arm_preparation_rejects_bad_design(tmp_path, monkeypatch, broken):
    stages = {
        "test": Stage("test", "test", 1, 0, 20),
        "train_l1": Stage("train_l1", "train", 1, 0, 1),
        "train_l4": Stage("train_l4", "train", 1, 1, 4),
        "train_l20": Stage("train_l20", "train", 1, 4, 20),
        "val": Stage("val", "val", 1, 0, 4),
    }
    rows = {}
    for name, stage in stages.items():
        path = tmp_path / "gen" / name
        path.mkdir(parents=True)
        (path / "stage.json").write_text("{}")
        prompt = "train" if stage.split == "train" else stage.split
        if broken == "overlap" and name == "val":
            prompt = "test"
        rows[name] = pd.DataFrame({"prompt_hash": [prompt] * stage.n_samples, "rank": [0] * stage.n_samples,
                                   "sample_idx": range(stage.sample_start, stage.sample_end),
                                   "resp_len": [5] * stage.n_samples, "finish_reason": ["stop"] * stage.n_samples,
                                   "censored": [False] * stage.n_samples})
    if broken == "missing":
        rows["test"] = rows["test"].iloc[:-1]
    monkeypatch.setattr(prepare_experiment, "STAGES", stages)
    monkeypatch.setattr(prepare_experiment, "read_stage_config", lambda _root, name: {
        "n_prompts": stages[name].n_prompts, "settings": {"max_tokens": 8, "size_scale": 1.0}})
    monkeypatch.setattr(prepare_experiment, "chunk_paths", lambda *_: [])
    monkeypatch.setattr(prepare_experiment, "read_stage", lambda _root, name, _columns: rows[name])
    with pytest.raises(ValueError, match="missing or duplicate|overlap"):
        prepare_experiment.prepare(tmp_path / "gen", tmp_path / "data", tmp_path / "out", cap=8)
    assert not (tmp_path / "out").exists()


def test_validation_only_checkpoint_and_evaluation(tmp_path):
    enc = build_tiny_encoder(tmp_path / "encoder")
    data = tmp_path / "data"
    data.mkdir()
    df = make_fake_processed(60, seed=3)
    for split, frame in (("train", df[:40]), ("val", df[40:50]), ("test", df[50:])):
        frame.to_parquet(data / f"{split}.parquet", index=False)
    result = train.main(["--data_dir", str(data), "--encoder", str(enc), "--loss", "gaussian",
                         "--out_dir", str(tmp_path / "preds"), "--run_name", "g",
                         "--device", "cpu", "--max_steps", "2", "--bench_bs1", "0",
                         "--validation_only", "--save_model", "--no_progress"])
    run = tmp_path / "preds" / "g"
    assert not (run / "test.parquet").exists()
    val = pd.read_parquet(run / "val.parquet")
    (run / "val.parquet").rename(run / "saved_val.parquet")
    predict_split(run, data, "val", device="cpu")
    reproduced = pd.read_parquet(run / "val.parquet")
    np.testing.assert_allclose(val["pred_mean"], reproduced["pred_mean"], rtol=1e-6)
    np.testing.assert_allclose(val["pred_sigma"], reproduced["pred_sigma"], rtol=1e-6)
    predict_split(run, data, "test", device="cpu")
    metrics = eval_dist.main(["--preds_dir", str(run.parent), "--runs", "g", "--out_dir", str(tmp_path / "eval")])
    pred = pd.read_parquet(run / "test.parquet")
    assert metrics.loc[0, "nll"] == pytest.approx(gaussian.nll(pred.pred_mean, pred.pred_sigma, pred.resp_len))
    assert result["meta"]["gaussian_nll"].endswith("uncensored")


@pytest.mark.parametrize(("max_steps", "expected"), [(None, [1, 2]), (7, [1])])
def test_epoch_callback_only_after_complete_epochs(tmp_path, max_steps, expected):
    enc = build_tiny_encoder(tmp_path / "encoder")
    data = tmp_path / "data"
    data.mkdir()
    df = make_fake_processed(60, seed=3)
    for split, frame in (("train", df[:40]), ("val", df[40:50]), ("test", df[50:])):
        frame.to_parquet(data / f"{split}.parquet", index=False)
    run = tmp_path / "preds" / "epochs"
    observed = []

    def on_epoch(epoch):
        log = pd.read_csv(run / "train_log.csv")
        model = torch.load(run / "epochs" / f"epoch-{epoch:04d}" / "model.pt",
                           map_location="cpu", weights_only=True)
        assert model["epoch"] == epoch and model["step"] == epoch * 5
        observed.append((epoch, log["epoch"].iloc[-1]))

    argv = ["--data_dir", str(data), "--encoder", str(enc), "--loss", "gaussian",
            "--out_dir", str(run.parent), "--run_name", run.name, "--batch_size", "8",
            "--epochs", "2", "--device", "cpu", "--bench_bs1", "0",
            "--validation_only", "--no_progress"]
    if max_steps is not None:
        argv += ["--max_steps", str(max_steps)]
    train.main(argv, on_epoch_complete=on_epoch)
    assert observed == [(epoch, epoch) for epoch in expected]
    assert sorted(p.name for p in (run / "epochs").iterdir()) == [
        f"epoch-{epoch:04d}" for epoch in expected
    ]
    assert not (run / "model.pt").exists()


def test_epoch_checkpoint_resume_matches_uninterrupted_run(tmp_path):
    enc = build_tiny_encoder(tmp_path / "encoder")
    data = tmp_path / "data"
    data.mkdir()
    df = make_fake_processed(60, seed=3)
    for split, frame in (("train", df[:40]), ("val", df[40:50]), ("test", df[50:])):
        frame.to_parquet(data / f"{split}.parquet", index=False)
    common = ["--data_dir", str(data), "--encoder", str(enc), "--loss", "gaussian",
              "--out_dir", str(tmp_path / "preds"), "--batch_size", "8", "--epochs", "3",
              "--device", "cpu", "--bench_bs1", "0", "--validation_only", "--save_model",
              "--eval_every_epoch", "--no_progress"]
    baseline = train.main(common + ["--run_name", "baseline"])
    args = common + ["--run_name", "resumed"]
    run = tmp_path / "preds" / "resumed"
    checkpoint = run / "training_checkpoint.pt"
    def interrupt(epoch):
        if epoch == 1:
            assert (run / "epochs" / "epoch-0001" / "model.pt").is_file()
            assert torch.load(checkpoint, map_location="cpu", weights_only=False)["epoch"] == 1
            raise RuntimeError("simulated interruption")
    with pytest.raises(RuntimeError, match="simulated interruption"):
        train.main(args, checkpoint_path=checkpoint, on_epoch_complete=interrupt)
    assert checkpoint.is_file()
    epoch1 = run / "epochs" / "epoch-0001" / "model.pt"
    original_epoch1 = epoch1.read_bytes()
    assert not (run / "model.pt").exists()
    assert pd.read_csv(run / "val_history.csv")["step"].tolist() == [5]
    with pytest.raises(ValueError, match="incompatible"):
        train.main(args + ["--lr", "0.001"], checkpoint_path=checkpoint, resume=True)

    baseline_epoch2 = tmp_path / "preds" / "baseline" / "epochs" / "epoch-0002" / "model.pt"
    replay_epoch2 = run / "epochs" / "epoch-0002" / "model.pt"
    replay_epoch2.parent.mkdir(parents=True)
    conflicting = torch.load(baseline_epoch2, map_location="cpu", weights_only=True)
    conflicting["epoch"] = 99
    torch.save(conflicting, replay_epoch2)
    conflict_bytes = replay_epoch2.read_bytes()
    with pytest.raises(FileExistsError, match="differs from existing snapshot"):
        train.main(args, checkpoint_path=checkpoint, resume=True)
    assert replay_epoch2.read_bytes() == conflict_bytes
    assert torch.load(checkpoint, map_location="cpu", weights_only=False)["epoch"] == 1
    shutil.copyfile(baseline_epoch2, replay_epoch2)
    replay_bytes = replay_epoch2.read_bytes()
    result = train.main(args, checkpoint_path=checkpoint, resume=True)
    assert result["meta"]["steps"] == 15
    assert epoch1.read_bytes() == original_epoch1 and replay_epoch2.read_bytes() == replay_bytes
    assert sorted(p.name for p in (run / "epochs").iterdir()) == ["epoch-0001", "epoch-0002", "epoch-0003"]
    expected = pd.read_parquet(f"{baseline['run_dir']}/val.parquet")
    actual = pd.read_parquet(run / "val.parquet")
    np.testing.assert_array_equal(actual["pred_mean"], expected["pred_mean"])
    np.testing.assert_array_equal(actual["pred_sigma"], expected["pred_sigma"])
    history = pd.read_csv(run / "val_history.csv")
    assert history["step"].tolist() == [5, 10, 15]
    pd.testing.assert_frame_equal(history, pd.read_csv(f"{baseline['run_dir']}/val_history.csv"))

    stopped = train.main(common + ["--run_name", "early"],
                         on_epoch_complete=lambda epoch: epoch == 1)
    assert stopped["meta"]["steps"] == 5 and stopped["meta"]["stopped_early"]
    assert (tmp_path / "preds" / "early" / "model.pt").is_file()
    early_snapshot = tmp_path / "preds" / "early" / "epochs" / "epoch-0001"
    early_pred = pd.read_parquet(predict_split(early_snapshot, data, "val", device="cpu"))
    early_final = pd.read_parquet(tmp_path / "preds" / "early" / "val.parquet")
    np.testing.assert_array_equal(early_pred["pred_mean"], early_final["pred_mean"])
    np.testing.assert_array_equal(early_pred["pred_sigma"], early_final["pred_sigma"])
    assert pd.read_csv(tmp_path / "preds" / "early" / "val_history.csv")["step"].tolist() == [5]
