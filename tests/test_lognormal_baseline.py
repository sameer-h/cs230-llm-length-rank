"""Compatibility with the merged uncensored log-normal baseline and its policies."""
import numpy as np
import pandas as pd
import pytest
import torch
from scipy.integrate import quad
from scipy.stats import lognorm

from lenrank import eval_dist as E, lognormal as N, train
from lenrank.predict_parametric import predict_split
from lenrank.testing_utils import build_tiny_encoder, make_fake_processed


def test_uncapped_density_and_crps_match_scipy():
    raw = torch.tensor([[2., 0.1], [4., -0.5]], requires_grad=True)
    y = torch.tensor([4., 80.])
    mu, sigma = N.parameters(raw).detach().numpy().T
    expected = -lognorm.logpdf(y.numpy(), s=sigma, scale=np.exp(mu)) - 0.5 * np.log(2 * np.pi)
    loss = N.nll_torch(raw, y)
    assert loss.item() == pytest.approx(expected.mean(), rel=1e-6)
    assert N.nll(mu, sigma, y) == pytest.approx(expected.mean(), rel=1e-6)
    loss.backward()
    assert torch.isfinite(raw.grad).all()
    d = lognorm(s=0.6, scale=20)
    expected_crps = quad(lambda x: d.cdf(x)**2, 0, 30)[0] + quad(lambda x: d.sf(x)**2, 30, np.inf)[0]
    assert N.crps([np.log(20)], [0.6], [30])[0] == pytest.approx(expected_crps, abs=1e-7)
    assert N.mean([np.log(5000)], [1])[0] > 2048
    assert N.quantiles([np.log(5000)], [1], [0.9])[0, 0] > 2048
    assert N.quantiles([np.log(5000)], [1], [0.9], cap=2048)[0, 0] == 2048


@pytest.mark.parametrize("policy", N.EVALUATION_POLICIES)
def test_uncapped_selected_checkpoint_preserves_evaluation_policy(tmp_path, policy):
    encoder = build_tiny_encoder(tmp_path / "encoder")
    data = tmp_path / "data"
    data.mkdir()
    df = make_fake_processed(60, seed=3)
    df["censored"] = False
    df.loc[[42, 52], "resp_len"] = 3000
    for split, frame in (("train", df[:40]), ("val", df[40:50]), ("test", df[50:])):
        frame.to_parquet(data / f"{split}.parquet", index=False)
    result = train.main(["--data_dir", str(data), "--encoder", str(encoder), "--loss", "lognormal",
                         "--lognormal_eval_policy", policy, "--out_dir", str(tmp_path / "preds"),
                         "--run_name", "lognormal-1x-s0", "--epochs", "1", "--batch_size", "8",
                         "--select_best", "val_crps", "--save_model", "--device", "cpu",
                         "--bench_bs1", "0", "--validation_only", "--no_progress"])
    run = tmp_path / "preds" / "lognormal-1x-s0"
    original = pd.read_parquet(run / "val.parquet")
    (run / "val.parquet").rename(run / "saved_val.parquet")
    predict_split(run, data, "val", device="cpu", expected_loss="lognormal")
    reproduced = pd.read_parquet(run / "val.parquet")
    np.testing.assert_allclose(original["score"], reproduced["score"], rtol=1e-6)
    np.testing.assert_allclose(reproduced["score"], N.mean(reproduced.pred_lognormal_mu, reproduced.pred_lognormal_sigma))
    predict_split(run, data, "test", device="cpu")
    r = E.load_run(run.parent, run.name, "test", None, None, 2048)
    metrics, _ = E.evaluate_run(r, 2048, [0.5, 0.9])
    pred = r["df"]
    expected = N.crps(pred.pred_lognormal_mu, pred.pred_lognormal_sigma, pred.resp_len,
                      cap=2048 if policy == N.CAP_POLICY else None, censored=pred.censored).mean()
    assert metrics["crps"] == pytest.approx(expected)
    assert metrics["nll"] == pytest.approx(N.nll(pred.pred_lognormal_mu, pred.pred_lognormal_sigma, pred.resp_len))
    assert metrics["evaluation_policy"] == policy
    assert result["meta"]["lognormal_basis_revision"] == N.BASIS_REVISION
    capped = {"kind": "lognormal", "meta": {"loss": "lognormal_censored", "evaluation_policy": N.CAP_POLICY}}
    if policy == N.POLICY:
        with pytest.raises(ValueError, match="cannot compare"):
            E.require_compatible_policies([r, capped])
    else:
        assert E.require_compatible_policies([r, capped]) == N.CAP_POLICY
