"""Tests for lenrank.dist (bins, CDF, quantiles, CRPS, coverage, censored NLL) and the
distribution / L1 training and evaluation path (CPU, tiny encoder)."""
from __future__ import annotations

import json
import math
import shutil

import numpy as np
import pandas as pd
import pytest
import torch

from lenrank import dist as D
from lenrank import eval_dist, train
from lenrank.testing_utils import build_tiny_encoder, make_fake_processed

CAP = 2048.0
EDGES = D.make_log_bins(CAP, 64)
B = len(EDGES)


# ----------------------------------------------------------------------------- helpers


def random_probs(rng, n, alpha=0.5, overflow=True):
    P = rng.dirichlet(np.full(B, alpha), size=n)
    if not overflow:
        P[:, -1] = 0.0
        P /= P.sum(axis=1, keepdims=True)
    return P


def discretized_lognormal(mu, sigma, edges=EDGES):
    """Bin probabilities of a lognormal(mu, sigma) length; mass above the cap goes to overflow."""
    from scipy.stats import norm

    cdf = norm.cdf((np.log(edges) - mu) / sigma)
    p = np.diff(np.concatenate([[0.0], cdf]))  # mass below edges[0] folds into bin 0
    p = np.append(p[1:], 1.0 - cdf[-1])
    p[0] += norm.cdf(-mu / sigma)
    return p / p.sum()


def sample_binned(P, rng, edges=EDGES):
    """Draw one length per row: a bin from P, then log-uniform inside it; overflow -> cap (censored)."""
    n, b = P.shape[0], len(edges)
    k = np.minimum((P.cumsum(axis=1) < rng.random(n)[:, None]).sum(axis=1), b - 1)
    kf = np.minimum(k, b - 2)
    le = np.log(edges)
    y = np.exp(le[kf] + rng.random(n) * (le[kf + 1] - le[kf]))
    cens = k == b - 1
    return np.where(cens, edges[-1], y), cens


def crps_kernel_reference(p, y, edges=EDGES, m=4000):
    """CRPS(F, y) = E|X - y| - 0.5 E|X - X'| (Gneiting and Raftery 2007, eq. 21) on a fine discretization.

    X is the binned distribution clipped at the cap, whose CRPS over the real line equals the
    CRPS over [1, cap] of the unclipped forecast.
    """
    le = np.log(edges)
    u = (np.arange(m) + 0.5) / m
    x = np.exp(le[:-1, None] + u[None, :] * np.diff(le)[:, None]).ravel()
    w = np.repeat(p[:-1] / m, m)
    x, w = np.append(x, edges[-1]), np.append(w, p[-1])
    o = np.argsort(x)
    x, w = x[o], w[o]
    C = np.cumsum(w)
    e_xx = 2.0 * np.sum(w * x * ((C - w) - (1.0 - C)))
    return float(np.sum(w * np.abs(x - y)) - 0.5 * e_xx)


# ----------------------------------------------------------------------------- bins


def test_make_log_bins_shape_endpoints_and_spacing():
    assert EDGES.shape == (64,) and EDGES[0] == 1.0 and EDGES[-1] == CAP
    ratio = EDGES[1:] / EDGES[:-1]
    np.testing.assert_allclose(ratio, CAP ** (1 / 63), rtol=1e-12)
    np.testing.assert_array_equal(D.make_log_bins(100, 2), [1.0, 100.0])
    with pytest.raises(ValueError):
        D.make_log_bins(2048, 1)


def test_bin_index_edge_cases():
    y = np.array([0.0, 0.5, 1.0, EDGES[1] - 1e-9, EDGES[1], EDGES[10], 2047.0, 2047.999, 2048.0, 2049.0, 1e7])
    np.testing.assert_array_equal(D.bin_index(y, EDGES), [0, 0, 0, 0, 1, 10, 62, 62, 63, 63, 63])
    ints = np.arange(1, 5000)
    b = D.bin_index(ints, EDGES)
    assert np.all(np.diff(b) >= 0) and b.min() == 0 and b.max() == B - 1
    finite = ints < CAP
    assert np.all((EDGES[b[finite]] <= ints[finite]) & (ints[finite] < EDGES[b[finite] + 1]))


def test_censored_flags_column_or_cap():
    y = np.array([10, 2047, 2048, 3000, 500])
    np.testing.assert_array_equal(D.censored_flags(y, CAP), [0, 0, 1, 1, 0])
    np.testing.assert_array_equal(D.censored_flags(y, CAP, np.array([0, 1, 0, 0, 1])), [0, 1, 1, 1, 1])
    np.testing.assert_array_equal(D.censored_flags(y, CAP, [False, False, True, False, False]), [0, 0, 1, 1, 0])


# ----------------------------------------------------------------------------- CDF, quantiles, mean


def test_cdf_on_grid_uniform_log_and_overflow():
    P = np.zeros((2, B))
    P[0, :-1] = 1.0  # uniform over the finite bins -> F(z) = log z / log cap
    P[1, :-1], P[1, -1] = 0.7 / 63, 0.3
    z = np.array([0.5, 1.0, 3.0, 100.0, 2048.0, 5000.0])
    F = D.probs_to_cdf_on_grid(P, EDGES, z)
    np.testing.assert_allclose(F[0, 1:5], np.log(z[1:5]) / np.log(CAP), atol=1e-12)
    assert F[0, 0] == 0.0 and F[1, 0] == 0.0
    assert F[1, 4] == pytest.approx(0.7) and F[1, 5] == pytest.approx(0.7)  # overflow mass sits above the cap
    rng = np.random.default_rng(0)
    Fg = D.probs_to_cdf_on_grid(random_probs(rng, 20), EDGES, np.geomspace(1, CAP, 300))
    assert np.all(np.diff(Fg, axis=1) >= -1e-12)
    np.testing.assert_allclose(D.probs_to_cdf_on_grid(P, EDGES, EDGES[:-1])[1], np.arange(63) * 0.7 / 63, atol=1e-12)


def test_quantiles_exact_and_monotone():
    P = np.zeros((3, B))
    P[0, :-1] = 1.0
    P[1, 20] = 1.0
    P[2, 10], P[2, -1] = 0.5, 0.5
    qs = [0.05, 0.25, 0.5, 0.75, 0.95]
    Q = D.quantiles(P, EDGES, qs)
    np.testing.assert_allclose(Q[0], CAP ** np.array(qs), rtol=1e-10)
    assert Q[1, 2] == pytest.approx(math.sqrt(EDGES[20] * EDGES[21]))  # median of one bin: geometric midpoint
    assert EDGES[20] <= Q[1].min() and Q[1].max() <= EDGES[21]
    assert Q[2, 4] == CAP and Q[2, 3] == CAP  # quantiles in the overflow bin report the cap
    assert Q[2, 0] == pytest.approx(EDGES[10] * (EDGES[11] / EDGES[10]) ** 0.1)
    rng = np.random.default_rng(1)
    Qr = D.quantiles(random_probs(rng, 200, alpha=0.2), EDGES, np.linspace(0, 1, 41))
    assert np.all(np.diff(Qr, axis=1) >= -1e-9) and Qr.min() >= 1.0 and Qr.max() <= CAP
    assert D.quantiles(P[0], EDGES, 0.5).shape == (1,)


def test_mean_length_representatives():
    P = np.zeros((3, B))
    P[0, 5], P[1, -1] = 1.0, 1.0
    P[2, 30], P[2, -1] = 0.5, 0.5
    m = D.mean_length(P, EDGES)
    assert m[0] == pytest.approx(math.sqrt(EDGES[5] * EDGES[6]))
    assert m[1] == CAP and m[2] == pytest.approx(0.5 * math.sqrt(EDGES[30] * EDGES[31]) + 0.5 * CAP)
    assert D.mean_length(P, EDGES, overflow_value=4000.0)[1] == 4000.0
    np.testing.assert_allclose(D.mean_length(P * 3.0, EDGES), m)  # rows are renormalized


# ----------------------------------------------------------------------------- CRPS


def test_crps_point_prediction_is_absolute_error():
    yhat = np.array([5.0, 300.0, 3000.0, -2.0, 700.0, 100.0])
    y = np.array([10.0, 100.0, 50.0, 4000.0, 700.0, 30.0])
    cens = np.array([0, 0, 0, 0, 0, 1])  # the flagged row is scored as y >= cap
    got = D.crps(yhat, y, None, CAP, cens, reduction="none")
    np.testing.assert_allclose(got, [5.0, 200.0, 1998.0, 2047.0, 0.0, 1948.0])
    assert D.crps(yhat, y, None, CAP, cens) == pytest.approx(got.mean())


@pytest.mark.parametrize("yhat", [3.0, 57.0, 400.0, 1500.0])
def test_crps_of_near_point_mass_matches_absolute_error(yhat):
    """A one-bin distribution 0.2% wide is a point mass up to grid tolerance."""
    edges = np.array([1.0, yhat / 1.001, yhat * 1.001, CAP])
    P = np.tile([0.0, 1.0, 0.0, 0.0], (6, 1))
    y = np.array([1.0, 2.0, 80.0, 333.0, 1999.0, 2048.0])
    got = D.crps(P, y, edges, CAP, reduction="none")
    expected = np.abs(yhat - np.minimum(y, CAP))
    tol = 0.003 * max(yhat, 1.0) + 1e-6
    np.testing.assert_allclose(got, expected, atol=tol)


def test_crps_matches_kernel_form_reference():
    rng = np.random.default_rng(2)
    for alpha in (0.05, 0.5, 3.0):
        P = random_probs(rng, 4, alpha=alpha)
        y = np.array([1.0, 17.0, 640.0, 2048.0])
        got = D.crps(P, y, EDGES, CAP, reduction="none")
        for i in range(4):
            ref = crps_kernel_reference(P[i], y[i])
            assert got[i] == pytest.approx(ref, rel=2e-3), (alpha, i)


def test_crps_censored_equals_integral_of_f_squared():
    P = random_probs(np.random.default_rng(3), 5)
    a = D.crps(P, np.full(5, 3000.0), EDGES, CAP, reduction="none")  # y >= cap
    b = D.crps(P, np.full(5, 100.0), EDGES, CAP, censored=np.ones(5), reduction="none")  # flagged
    z = np.geomspace(1, CAP, 200_001)
    F = D.probs_to_cdf_on_grid(P, EDGES, z)
    ref = np.trapezoid(F**2, z, axis=1) if hasattr(np, "trapezoid") else np.trapz(F**2, z, axis=1)
    np.testing.assert_allclose(a, ref, rtol=1e-4)
    np.testing.assert_allclose(b, a)


def test_crps_chunking_and_input_checks():
    rng = np.random.default_rng(4)
    P = random_probs(rng, 50)
    y = rng.integers(1, 3000, size=50).astype(float)
    np.testing.assert_allclose(D.crps(P, y, EDGES, CAP, reduction="none", chunk_rows=7),
                               D.crps(P, y, EDGES, CAP, reduction="none"), rtol=1e-12)
    with pytest.raises(ValueError):
        D.crps(P, y, EDGES, 1024.0)  # overflow bin must start at the cap
    with pytest.raises(ValueError):
        D.crps(P[:, :10], y, EDGES, CAP)


def test_crps_and_nll_prefer_the_true_distribution():
    """Proper scoring: in expectation the generating distribution beats shifted or blurred ones."""
    rng = np.random.default_rng(5)
    n = 4000
    mus = rng.uniform(3.0, 6.5, size=n)
    P = np.stack([discretized_lognormal(m, 0.6) for m in mus])
    y, cens = sample_binned(P, rng)
    shifted = np.stack([discretized_lognormal(m + 0.4, 0.6) for m in mus])
    wide = np.stack([discretized_lognormal(m, 1.2) for m in mus])
    narrow = np.stack([discretized_lognormal(m, 0.3) for m in mus])
    true_crps = D.crps(P, y, EDGES, CAP, cens)
    true_nll = D.censored_nll(P, y, EDGES, cens)
    for Q in (shifted, wide, narrow):
        assert true_crps < D.crps(Q, y, EDGES, CAP, cens)
        assert true_nll < D.censored_nll(Q, y, EDGES, cens)


# ----------------------------------------------------------------------------- coverage


def test_coverage_of_calibrated_forecasts_matches_nominal():
    rng = np.random.default_rng(6)
    P = random_probs(rng, 20_000, alpha=0.3, overflow=False)
    y, _ = sample_binned(P, rng)
    levels = [0.1, 0.5, 0.8, 0.9]
    cov = D.coverage(P, y, EDGES, CAP, level=levels)
    np.testing.assert_allclose(cov, levels, atol=0.015)
    assert isinstance(D.coverage(P, y, EDGES, CAP, level=0.9), float)
    # a forecast that is too sharp under-covers
    sharp = np.zeros_like(P)
    sharp[np.arange(len(P)), P.argmax(axis=1)] = 1.0
    assert D.coverage(sharp, y, EDGES, CAP, level=0.9) < 0.8


def test_coverage_censored_rule():
    P = np.zeros((2, B))
    P[0, 30], P[0, -1] = 0.5, 0.5  # upper 95% quantile is the cap
    P[1, 30] = 1.0  # all mass well below the cap
    y = np.array([5000.0, 5000.0])
    np.testing.assert_array_equal([D.coverage(P[i : i + 1], y[i : i + 1], EDGES, CAP) for i in range(2)], [1.0, 0.0])
    mid = math.sqrt(EDGES[30] * EDGES[31])
    assert D.coverage(P[1:], [mid], EDGES, CAP, censored=[1]) == 0.0  # a flag overrides an in-range length


# ----------------------------------------------------------------------------- censored NLL


def nll_loop_reference(logits, y, cens):
    p = torch.softmax(torch.as_tensor(logits, dtype=torch.float64), dim=-1).numpy()
    le = np.log(EDGES)
    total = 0.0
    for i in range(len(y)):
        c = cens[i] or y[i] >= CAP
        b = int(np.searchsorted(EDGES, min(y[i], CAP) if c else y[i], side="right") - 1)
        b = min(max(b, 0), B - 1)
        if not c:
            total += -math.log(p[i, b])
        elif b == B - 1:
            total += -math.log(p[i, -1])
        else:
            frac = (math.log(y[i]) - le[b]) / (le[b + 1] - le[b])
            total += -math.log((1 - frac) * p[i, b] + p[i, b + 1 :].sum())
    return total / len(y)


def test_censored_nll_matches_reference_and_numpy():
    rng = np.random.default_rng(7)
    logits = rng.normal(size=(9, B)) * 2
    y = np.array([1.0, 2.0, 57.0, 700.0, 2047.0, 2048.0, 9000.0, 300.0, 1.0])
    cens = np.array([0, 0, 0, 0, 0, 1, 0, 1, 0], dtype=bool)  # row 6: >= cap without a flag; row 7: censored below cap
    got = D.censored_nll_torch(torch.tensor(logits, dtype=torch.float32), torch.tensor(y), torch.tensor(cens), EDGES)
    ref = nll_loop_reference(logits, y, cens)
    assert got.item() == pytest.approx(ref, rel=1e-5)
    probs = torch.softmax(torch.tensor(logits), dim=-1).numpy()
    assert D.censored_nll(probs, y, EDGES, cens) == pytest.approx(ref, rel=1e-9)
    # without flags only y >= cap is censored
    ref_nf = nll_loop_reference(logits, y, np.zeros(9, dtype=bool))
    assert D.censored_nll_torch(torch.tensor(logits), torch.tensor(y), None, EDGES).item() == pytest.approx(ref_nf, rel=1e-5)


def test_censored_nll_gradients():
    logits = torch.zeros(3, B, requires_grad=True)
    y = torch.tensor([100.0, 3000.0, 2048.0])
    cens = torch.tensor([False, False, True])
    loss = D.censored_nll_torch(logits, y, cens, EDGES)
    assert loss.item() == pytest.approx(math.log(B), rel=1e-6)  # uniform prediction
    loss.backward()
    g = logits.grad
    b = int(D.bin_index([100.0], EDGES)[0])
    assert g[0, b] < 0 and torch.all(torch.cat([g[0, :b], g[0, b + 1 :]]) > 0)
    for r in (1, 2):  # censored rows push mass into the overflow bin only
        assert g[r, -1] < 0 and torch.all(g[r, :-1] > 0)
    np.testing.assert_allclose(g.sum(dim=1).numpy(), 0.0, atol=1e-7)
    # a censored row below the cap pushes mass to bins at or above it, and nowhere below
    logits2 = torch.zeros(1, B, requires_grad=True)
    D.censored_nll_torch(logits2, torch.tensor([300.0]), torch.tensor([True]), EDGES).backward()
    b300 = int(D.bin_index([300.0], EDGES)[0])
    assert torch.all(logits2.grad[0, :b300] > 0) and torch.all(logits2.grad[0, b300 + 1 :] < 0)


def test_censored_nll_half_precision_and_extreme_logits():
    lg = torch.randn(6, B).to(torch.float16).requires_grad_()
    y = torch.tensor([5.0, 50.0, 500.0, 2048.0, 3000.0, 800.0])
    cens = torch.tensor([0, 0, 0, 1, 0, 1])
    loss = D.censored_nll_torch(lg, y, cens, EDGES)
    assert loss.dtype == torch.float32 and torch.isfinite(loss)
    loss.backward()
    assert lg.grad.dtype == torch.float16 and torch.isfinite(lg.grad).all()
    ext = torch.zeros(4, B)
    ext[:, ::2] = 1e4
    ext[:, 1::2] = -1e4
    ext.requires_grad_()
    loss = D.censored_nll_torch(ext, torch.tensor([3.0, 3000.0, 400.0, 1.0]), torch.tensor([0, 0, 1, 0]), EDGES)
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(ext.grad).all()
    with pytest.raises(ValueError):
        D.censored_nll_torch(torch.zeros(2, 10), torch.tensor([1.0, 2.0]), None, EDGES)


# ----------------------------------------------------------------------------- train + eval end to end

N_TRAIN, N_VAL, N_PROMPTS, N_RESP = 900, 200, 60, 4
SMALL_CAP = 256


@pytest.fixture(scope="module")
def dist_env(tmp_path_factory):
    """Tiny encoder; train/val with a `censored` column; a multi-response test set (4 rows per prompt)."""
    root = tmp_path_factory.mktemp("dist")
    enc = build_tiny_encoder(root / "enc")
    data = root / "data"
    data.mkdir()
    df = make_fake_processed(N_TRAIN + N_VAL + N_PROMPTS, seed=3)
    df["censored"] = df["resp_len"] >= SMALL_CAP
    df.loc[df["censored"], "resp_len"] = SMALL_CAP  # generated data stops at the cap
    df.iloc[:N_TRAIN].reset_index(drop=True).to_parquet(data / "train.parquet", index=False)
    df.iloc[N_TRAIN : N_TRAIN + N_VAL].reset_index(drop=True).to_parquet(data / "val.parquet", index=False)
    base = df.iloc[N_TRAIN + N_VAL :].reset_index(drop=True)
    rng = np.random.default_rng(0)
    test = base.loc[base.index.repeat(N_RESP)].reset_index(drop=True)
    test["sample_idx"] = np.tile(np.arange(N_RESP), N_PROMPTS)
    test["conversation_id"] = test["prompt_hash"] + "-" + test["sample_idx"].astype(str)
    noisy = np.round(test["resp_len"] * np.exp(0.3 * rng.standard_normal(len(test)))).clip(1, SMALL_CAP)
    test["resp_len"] = noisy.astype(np.int32)
    test["censored"] = test["resp_len"] >= SMALL_CAP
    test.to_parquet(data / "test.parquet", index=False)
    out = root / "preds"
    runs = {}
    for loss in ("dist", "l1", "listmle"):
        argv = ["--data_dir", str(data), "--encoder", str(enc), "--loss", loss, "--run_name", f"db_{loss}",
                "--out_dir", str(out), "--no_progress", "--bench_bs1", "0", "--device", "cpu", "--lr", "1e-3",
                "--epochs", "2", "--max_steps", "40", "--eval_every_steps", "20", "--max_eval", "60", "--cap", str(SMALL_CAP)]
        runs[loss] = train.main(argv)
    return {"root": root, "data": data, "out": out, "test": test, "runs": runs}


def test_train_dist_writes_all_outputs(dist_env):
    run_dir = dist_env["out"] / "db_dist"
    test = dist_env["test"]
    pred = pd.read_parquet(run_dir / "test.parquet")
    assert list(pred.columns) == train.PRED_COLUMNS + ["prompt_hash", "censored"] + train.DIST_PRED_COLUMNS
    assert pred["conversation_id"].tolist() == test["conversation_id"].tolist()
    np.testing.assert_array_equal(pred["censored"].to_numpy(), test["censored"].to_numpy())
    probs = np.load(run_dir / "test_probs.npy")
    assert probs.dtype == np.float32 and probs.shape == (len(test), 64)
    np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-5)
    edges = D.make_log_bins(SMALL_CAP, 64)
    np.testing.assert_allclose(pred["score"], D.mean_length(probs, edges), rtol=1e-5)
    np.testing.assert_array_equal(pred["score"], pred["pred_mean"])
    q = pred[["pred_q05", "pred_q10", "pred_median", "pred_q90", "pred_q95"]].to_numpy()
    assert np.all(np.diff(q, axis=1) >= -1e-9) and q.min() >= 1 and q.max() <= SMALL_CAP
    assert np.load(run_dir / "val_probs.npy").shape == (N_VAL, 64)

    meta = json.loads((run_dir / "meta.json").read_text())
    assert meta["loss"] == "dist" and meta["n_outputs"] == 64 and meta["n_bins"] == 64 and meta["cap"] == SMALL_CAP
    np.testing.assert_allclose(meta["dist_edges"], edges)
    assert meta["head_bias_init"] == "prior" and meta["censoring"].startswith("censored column")
    assert set(meta["test_dist_metrics"]) == {"nll", "crps", "coverage_50", "coverage_90"}
    hist = pd.read_csv(run_dir / "val_history.csv")
    assert list(hist.columns) == train.val_history_columns("dist") and hist["step"].tolist() == [20, 40]
    assert np.isfinite(hist[["val_nll", "val_crps"]].to_numpy()).all()
    assert np.isfinite(pd.read_csv(run_dir / "train_log.csv")["loss"]).all()


def test_train_l1_writes_pred_len(dist_env):
    run_dir = dist_env["out"] / "db_l1"
    pred = pd.read_parquet(run_dir / "test.parquet")
    assert list(pred.columns) == train.PRED_COLUMNS + ["prompt_hash", "censored", "pred_len"]
    meta = json.loads((run_dir / "meta.json").read_text())
    np.testing.assert_allclose(pred["pred_len"], pred["score"] * meta["l1_scale"])
    train_df = pd.read_parquet(dist_env["data"] / "train.parquet")
    assert meta["l1_scale"] == pytest.approx(np.minimum(train_df["resp_len"], SMALL_CAP).mean())
    assert list(pd.read_csv(run_dir / "val_history.csv").columns) == train.val_history_columns("l1")


def test_eval_dist_on_trained_runs(dist_env):
    out = dist_env["root"] / "eval"
    metrics = eval_dist.main(["--preds_dir", str(dist_env["out"]), "--runs", "db_dist", "db_l1", "db_listmle",
                              "--cap", str(SMALL_CAP), "--out_dir", str(out)])
    m = metrics.set_index("run")
    assert list(m["kind"]) == ["dist", "point", "rank"]
    assert (m["n"] == N_PROMPTS * N_RESP).all() and (m["n_prompts"] == N_PROMPTS).all()
    assert (m["responses_per_prompt"] == N_RESP).all()
    cols = ["crps", "mae", "coverage_90", "coverage_50", "nll", "kendall_tau_b", "kendall_tau_b_median"]
    assert np.isfinite(m.loc["db_dist", cols].astype(float)).all()
    assert np.isnan(m.loc["db_l1", "kendall_tau_b_median"])
    assert m.loc["db_dist", "coverage_90"] >= m.loc["db_dist", "coverage_50"]
    assert np.isfinite(m.loc["db_l1", "crps"]) and np.isnan(m.loc["db_l1", "coverage_90"])
    assert m.loc["db_l1", "crps"] == pytest.approx(m.loc["db_l1", "mae"])
    assert np.isnan(m.loc["db_listmle", "crps"]) and np.isfinite(m.loc["db_listmle", "kendall_tau_b"])

    # tau uses per-prompt means, CRPS averages all responses
    test = dist_env["test"]
    pred = pd.read_parquet(dist_env["out"] / "db_l1" / "test.parquet")
    y_eff = np.where(test["censored"], SMALL_CAP, test["resp_len"]).astype(float)
    g = pd.DataFrame({"h": test["prompt_hash"], "y": y_eff, "s": pred["score"]}).groupby("h").mean()
    from scipy.stats import kendalltau

    assert m.loc["db_l1", "kendall_tau_b"] == pytest.approx(kendalltau(g["y"], g["s"]).statistic)
    assert m.loc["db_l1", "crps"] == pytest.approx(
        D.crps(pred["pred_len"].to_numpy(), test["resp_len"].to_numpy(), None, SMALL_CAP, test["censored"].to_numpy()))

    for name in ("metrics.csv", "coverage_curve.csv", "table_rows.tex", "calibration.pdf", "calibration.png", "eval_meta.json"):
        assert (out / name).exists(), name
    tex = (out / "table_rows.tex").read_text().strip().splitlines()
    assert len(tex) == 4 and all(line.rstrip().endswith("\\\\") for line in tex[1:])
    assert tex[3].count("--") == 4  # rank-only run: CRPS, both coverages and NLL empty
    curve = pd.read_csv(out / "coverage_curve.csv")
    assert set(curve["run"]) == {"db_dist"} and len(curve) == len(eval_dist.DEFAULT_LEVELS)


def test_eval_dist_rebuilds_missing_columns_and_checks_cap(dist_env):
    preds = dist_env["root"] / "preds_old"
    shutil.copytree(dist_env["out"] / "db_l1", preds / "old_l1")
    path = preds / "old_l1" / "test.parquet"
    full = pd.read_parquet(path)
    full.drop(columns=["prompt_hash", "censored", "pred_len"]).to_parquet(path, index=False)  # schema of older runs
    out = dist_env["root"] / "eval_old"
    m = eval_dist.main(["--preds_dir", str(preds), "--runs", "old_l1", "--cap", str(SMALL_CAP),
                        "--data_dir", str(dist_env["data"]), "--out_dir", str(out)]).iloc[0]
    assert m["kind"] == "point" and m["n_prompts"] == N_PROMPTS  # prompt_hash looked up from --data_dir
    ref = D.crps(full["pred_len"].to_numpy(), full["resp_len"].to_numpy(), None, SMALL_CAP, full["censored"].to_numpy())
    assert m["crps"] == pytest.approx(ref)
    assert not (out / "calibration.png").exists()
    with pytest.raises(ValueError, match="cap"):
        eval_dist.main(["--preds_dir", str(dist_env["out"]), "--runs", "db_dist", "--cap", "2048",
                        "--out_dir", str(dist_env["root"] / "eval_bad")])
