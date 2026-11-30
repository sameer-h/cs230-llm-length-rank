"""Tests for lenrank.logt (the TIE baseline's log-t distribution) and lenrank.train --loss tie."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

from lenrank import dist as D
from lenrank import eval_dist, logt, train
from lenrank.testing_utils import build_tiny_encoder, make_fake_processed

CAP = 2048.0


def sample(mu, sigma, n, rng, nu=logt.NU):
    return np.exp(mu + sigma * rng.standard_t(nu, size=n))


def test_fit_recovers_parameters_and_handles_degenerate_prompts():
    rng = np.random.default_rng(0)
    mu, sigma = logt.fit_one(np.log(sample(5.0, 0.4, 20000, rng)))
    assert mu == pytest.approx(5.0, abs=0.02) and sigma == pytest.approx(0.4, abs=0.02)
    assert logt.fit_one([3.0, 3.0, 3.0]) == (3.0, logt.SIGMA_MIN)
    assert logt.fit_one([2.5]) == (2.5, logt.SIGMA_MIN)
    lengths = np.concatenate([sample(4.0, 0.2, 400, rng), sample(6.0, 0.6, 400, rng), [7.0]])
    codes = np.concatenate([np.zeros(400, int), np.full(400, 2), [1]])
    perm = rng.permutation(len(codes))  # rows of a prompt need not be contiguous
    m, s = logt.fit_groups(lengths[perm], codes[perm])
    assert m[0] == pytest.approx(4.0, abs=0.05) and s[0] == pytest.approx(0.2, abs=0.04)
    assert m[2] == pytest.approx(6.0, abs=0.12) and s[2] == pytest.approx(0.6, abs=0.1)
    assert m[1] == pytest.approx(np.log(7.0)) and s[1] == logt.SIGMA_MIN
    with pytest.raises(ValueError, match="cover"):
        logt.fit_groups([5.0, 6.0], [0, 2])


def test_cdf_quantiles_and_censored_mean_agree_with_samples():
    rng = np.random.default_rng(1)
    mu, sigma = np.array([5.0, 6.5]), np.array([0.5, 0.9])
    q = logt.quantiles(mu, sigma, [0.1, 0.5, 0.9])
    np.testing.assert_allclose(logt.cdf(mu[:, None], sigma[:, None], q), [[0.1, 0.5, 0.9]] * 2, atol=1e-9)
    np.testing.assert_allclose(q[:, 1], np.exp(mu))
    for k in range(2):
        x = np.clip(sample(mu[k], sigma[k], 400000, rng), 1.0, CAP)
        assert logt.censored_mean(mu[k:k + 1], sigma[k:k + 1], CAP)[0] == pytest.approx(x.mean(), rel=0.01)
    with pytest.raises(ValueError):
        logt.quantiles(mu, -sigma, [0.5])


def test_crps_matches_the_sample_definition_and_the_point_limit():
    rng = np.random.default_rng(2)
    mu, sigma, y = 5.5, 0.7, np.array([20.0, 300.0, 1500.0, 2048.0])
    x = np.clip(sample(mu, sigma, 200000, rng), 1.0, CAP)
    x2 = np.clip(sample(mu, sigma, 200000, rng), 1.0, CAP)
    # CRPS = E|X - y| - 0.5 E|X - X'| for the forecast clipped to [1, cap] (Gneiting and Raftery 2007).
    expected = np.abs(x[None, :] - np.minimum(y, CAP)[:, None]).mean(axis=1) - 0.5 * np.abs(x - x2).mean()
    got = logt.crps(np.full(4, mu), np.full(4, sigma), y, CAP)
    np.testing.assert_allclose(got[:3], expected[:3], rtol=0.02)
    # A capped answer is scored as "at least the cap": integral of F^2, never above the uncensored score at the cap.
    grid = np.geomspace(1, CAP, 20001)
    f2 = logt.cdf(mu, sigma, grid) ** 2
    assert got[3] == pytest.approx(np.sum(0.5 * (f2[1:] + f2[:-1]) * np.diff(grid)), rel=1e-3)
    # A very narrow forecast is a point forecast: CRPS is the absolute error.
    narrow = logt.crps(np.full(3, np.log(200.0)), np.full(3, 1e-3), np.array([50.0, 200.0, 900.0]), CAP)
    np.testing.assert_allclose(narrow, [150.0, 0.0, 700.0], atol=0.5)
    np.testing.assert_allclose(narrow, D.crps(np.full(3, 200.0), np.array([50.0, 200.0, 900.0]), None, CAP, reduction="none"), atol=0.5)


def test_coverage_is_nominal_for_samples_from_the_forecast():
    rng = np.random.default_rng(3)
    n = 40000
    mu, sigma = rng.normal(5.0, 0.8, n), rng.uniform(0.2, 0.8, n)
    y = np.minimum(np.round(np.exp(mu + sigma * rng.standard_t(logt.NU, n))), CAP)
    cov = logt.coverage(mu, sigma, y, CAP, y >= CAP, [0.5, 0.9])
    assert cov[0] == pytest.approx(0.5, abs=0.02) and cov[1] == pytest.approx(0.9, abs=0.02)


def test_parameters_inverts_the_target_transform():
    stats = {"mu_mean": 5.0, "mu_std": 0.5, "s_mean": np.log1p(0.4), "s_std": 0.1}
    out = torch.tensor([[0.0, 0.0], [2.0, -1.0], [0.0, -100.0]])
    p = logt.parameters(out, stats).numpy()
    np.testing.assert_allclose(p[0], [5.0, 0.4], rtol=1e-5)
    np.testing.assert_allclose(p[1], [6.0, np.expm1(np.log1p(0.4) - 0.1)], rtol=1e-5)
    assert p[2, 1] == pytest.approx(logt.SIGMA_MIN)


@pytest.fixture(scope="module")
def multi(tmp_path_factory):
    """Splits with 5 answers per prompt, in the arm schema."""
    root = tmp_path_factory.mktemp("tie")
    enc = build_tiny_encoder(root / "enc")
    rng = np.random.default_rng(5)
    base = make_fake_processed(360, models_=("m",), seed=4)
    rows = base.loc[base.index.repeat(5)].reset_index(drop=True)
    rows["sample_idx"] = np.tile(np.arange(5, dtype=np.int32), len(base))
    rows["resp_len"] = np.clip(np.round(rows["resp_len"] * np.exp(0.35 * rng.standard_t(4, len(rows)))), 1, 2048).astype(np.int32)
    rows["censored"] = rows["resp_len"] >= 2048
    rows["conversation_id"] = rows["prompt_hash"] + "-" + rows["sample_idx"].astype(str)
    data = root / "data"
    data.mkdir()
    for name, (a, b) in {"train": (0, 240), "val": (240, 300), "test": (300, 360)}.items():
        rows[rows["prompt_hash"].isin(base["prompt_hash"].iloc[a:b])].reset_index(drop=True).to_parquet(data / f"{name}.parquet", index=False)
    return {"enc": str(enc), "data": str(data), "out": str(root / "preds")}


def test_tie_head_trains_selects_and_is_scored(multi):
    res = train.main(["--data_dir", multi["data"], "--encoder", multi["enc"], "--loss", "tie", "--run_name", "tie",
                      "--out_dir", multi["out"], "--no_progress", "--bench_bs1", "0", "--device", "cpu",
                      "--lr", "3e-3", "--epochs", "4", "--select_best", "val_crps", "--save_model"])
    meta = res["meta"]
    tie = meta["tie"]
    assert tie["nu"] == logt.NU and tie["n_prompts"] == 240 and tie["answers_per_prompt"] == 5 and tie["share_at_sigma_min"] < 0.05
    assert 0.1 < np.expm1(tie["s_mean"]) < 1.0  # the fitted scales are near the simulated 0.35
    hist = pd.read_csv(f"{res['run_dir']}/val_history.csv")
    assert list(hist.columns) == ["step", "kendall_tau_b", "weighted_pairwise_acc", "val_crps"]
    assert meta["selection"]["selected_epoch"] == int(hist["val_crps"].to_numpy().argmin()) + 1
    pred = pd.read_parquet(f"{res['run_dir']}/test.parquet")
    assert (pred["pred_logt_sigma"] >= logt.SIGMA_MIN).all() and pred["pred_q90"].between(1, 2048).all()
    assert (pred["pred_q10"] <= pred["pred_median"]).all() and (pred["pred_median"] <= pred["pred_q90"]).all()
    np.testing.assert_allclose(pred["score"], logt.censored_mean(pred["pred_logt_mu"], pred["pred_logt_sigma"], 2048))
    assert torch.load(f"{res['run_dir']}/model.pt", weights_only=True)["tie"]["mu_std"] == tie["mu_std"]

    out = f"{multi['out']}_eval"
    metrics = eval_dist.main(["--preds_dir", multi["out"], "--runs", "tie", "--split", "test", "--out_dir", out]).iloc[0]
    assert metrics["kind"] == "logt" and metrics["n_prompts"] == 60 and metrics["responses_per_prompt"] == 5
    assert metrics["crps"] == pytest.approx(meta["test_dist_metrics"]["crps"]) and metrics["kendall_tau_b"] > 0.3
    assert metrics["coverage_90"] == pytest.approx(meta["test_dist_metrics"]["coverage_90"])
    # Learns something: better than predicting one constant length for every prompt.
    y = pred["resp_len"].to_numpy(float)
    assert metrics["crps"] < np.abs(y - np.median(y)).mean()
