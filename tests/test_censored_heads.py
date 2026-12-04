"""Capped density/survival objectives, metrics, and selected-checkpoint inference."""
import json

import numpy as np
import pandas as pd
import pytest
import torch
from scipy.integrate import quad
from scipy.stats import lognorm, norm

from lenrank import eval_dist, gaussian as G, lognormal as LN, train
from lenrank.predict_gaussian import predict_split
from lenrank.testing_utils import build_tiny_encoder, make_fake_processed


@pytest.mark.parametrize("kind", ["gaussian", "lognormal"])
@pytest.mark.parametrize("flags", [[False, False, False], [True, True, True], [False, True, False]])
def test_censored_objectives_match_scipy(kind, flags):
    raw = torch.tensor([[0.5, 0.1], [1.0, -0.5], [2.0, 0.5]], requires_grad=True)
    y = torch.tensor([2., 4., 30.])
    cap = 20.
    if kind == "gaussian":
        mu, sigma = G.parameters(raw, 10., 0.001).detach().numpy().T
        distribution = norm(loc=mu, scale=sigma)
        value = G.censored_nll_torch(raw, y, 10., 0.001, cap, flags)
        numpy_value = G.censored_nll(mu, sigma, y.numpy(), cap, flags)
    else:
        mu, sigma = LN.parameters(raw).detach().numpy().T
        distribution = lognorm(s=sigma, scale=np.exp(mu))
        value = LN.censored_nll_torch(raw, y, cap, flags)
        numpy_value = LN.censored_nll(mu, sigma, y.numpy(), cap, flags)
    t = np.clip(y.numpy(), 1, cap)
    c = np.array(flags) | (y.numpy() >= cap)
    expected = -np.where(c, distribution.logsf(t), distribution.logpdf(t)).mean()
    assert value.item() == pytest.approx(expected, rel=2e-6)
    assert numpy_value == pytest.approx(expected, rel=2e-6)
    value.backward()
    assert torch.isfinite(raw.grad).all()


@pytest.mark.parametrize("head", train.CENSORED_HEADS)
def test_extreme_tail_gradients_and_censor_direction(head):
    raw = torch.tensor([[-100., -50.], [100., 100.], [0., -50.]], requires_grad=True)
    y = torch.tensor([2048., 2048., 2048.])
    fn = train.make_loss_fn(head, 0, 1, None, censored=np.ones(3, bool), cap=2048, gaussian_scale=100.)
    value = fn(raw, {"resp_len": y, "index": torch.arange(3)})
    value.backward()
    assert torch.isfinite(value) and torch.isfinite(raw.grad).all()
    assert raw.grad[0, 0] < 0  # cap hits must push location up, not regress to an exact target


@pytest.mark.parametrize("bad_y,bad_flags", [([np.nan], [0]), ([-1], [0]), ([4], [np.nan]), ([4], [2])])
def test_rejects_malformed_observations(bad_y, bad_flags):
    with pytest.raises(ValueError):
        G.censored_nll([3], [1], bad_y, 2048, bad_flags)
    with pytest.raises(ValueError):
        LN.censored_nll_torch(torch.zeros(1, 2), torch.tensor(bad_y), 2048, bad_flags)


def test_capped_lognormal_metrics_and_extreme_predictions():
    mu, sigma = np.log([10., 100., 2000.]), np.array([0.001, 0.8, 2.])
    cap = 2048
    expected = [1 + quad(lambda x: lognorm.sf(x, s=s, scale=np.exp(m)), 1, cap,
                        points=[x for x in np.exp(m + np.array([-8, 0, 8]) * s) if 1 < x < cap],
                        epsabs=1e-7)[0] for m, s in zip(mu, sigma)]
    np.testing.assert_allclose(LN.capped_mean(mu, sigma, cap), expected, atol=1e-6)
    np.testing.assert_allclose(LN.capped_mean([-1e4, 1e4], [0.001, 0.001], cap), [1, cap])
    q = LN.quantiles([1e4], [1.], [0.5, 0.95], cap)
    assert np.array_equal(q, [[cap, cap]])
    assert LN.coverage([1e4], [1.], [cap], [0.9], cap=cap, censored=[True])[0] == 1
    y = [30.]
    got = LN.crps([np.log(20)], [0.5], y, cap)[0]
    d = lognorm(s=0.5, scale=20)
    expected_crps = quad(lambda x: d.cdf(x)**2, 1, 30)[0] + quad(lambda x: d.sf(x)**2, 30, cap)[0]
    assert got == pytest.approx(expected_crps, abs=1e-3)


@pytest.mark.parametrize("head", train.CENSORED_HEADS)
def test_selected_model_roundtrip_and_evaluation(tmp_path, head):
    encoder = build_tiny_encoder(tmp_path / "encoder")
    data = tmp_path / "data"
    data.mkdir()
    df = make_fake_processed(60, seed=3)
    df["censored"] = False
    df.loc[[3, 42, 52], "resp_len"] = 2048
    df.loc[[7, 45, 54], "censored"] = True  # explicit censoring below the cap
    for split, frame in (("train", df[:40]), ("val", df[40:50]), ("test", df[50:])):
        frame.to_parquet(data / f"{split}.parquet", index=False)
    result = train.main(["--data_dir", str(data), "--encoder", str(encoder), "--loss", head,
                         "--out_dir", str(tmp_path / "preds"), "--run_name", head,
                         "--batch_size", "8", "--epochs", "2", "--select_best", "val_crps",
                         "--device", "cpu", "--bench_bs1", "0", "--validation_only", "--no_progress"])
    run = tmp_path / "preds" / head
    assert (run / "model.pt").exists()
    assert result["meta"]["selection"]["selected_epoch"] in (1, 2)
    original = pd.read_parquet(run / "val.parquet")
    (run / "val.parquet").rename(run / "original.parquet")
    predict_split(run, data, "val", device="cpu")
    reproduced = pd.read_parquet(run / "val.parquet")
    np.testing.assert_allclose(original["score"], reproduced["score"], rtol=1e-6)
    assert original["pred_q95"].between(1, 2048).all()
    predict_split(run, data, "test", device="cpu")
    loaded = eval_dist.load_run(run.parent, head, "test", None, None, 2048)
    row, _ = eval_dist.evaluate_run(loaded, 2048, [0.5, 0.9])
    pred = pd.read_parquet(run / "test.parquet")
    if head == "gaussian_censored":
        expected = G.censored_nll(pred.pred_mean, pred.pred_sigma, pred.resp_len, 2048, pred.censored)
    else:
        expected = LN.censored_nll(pred.pred_lognormal_mu, pred.pred_lognormal_sigma, pred.resp_len, 2048, pred.censored)
    assert row["nll"] == pytest.approx(expected)
    assert "full constant" in row["nll_convention"]
    with pytest.raises(ValueError, match="cap"):
        eval_dist.load_run(run.parent, head, "test", None, None, 1024)
    (run / "test.parquet").unlink()
    changed = df[50:].copy()
    changed["resp_len"] += 1
    changed.to_parquet(data / "test.parquet", index=False)
    with pytest.raises(ValueError, match="fingerprint"):
        predict_split(run, data, "test", device="cpu")
    checkpoint = torch.load(run / "model.pt", map_location="cpu", weights_only=True)
    assert checkpoint["objective"] == result["meta"]["objective"]
    assert len(json.loads((run / "meta.json").read_text())["data_sha256"]) == 3
