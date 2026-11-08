"""Tests for lenrank.sim.simulator: reference equivalence, queueing theory, experiment driver."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from lenrank import metrics as M
from lenrank.sim.simulator import (
    RESULT_COLUMNS,
    paired_bootstrap_ci,
    run_experiment,
    simulate_queue,
)


def _reference_queue(a, s, p):
    """Naive O(n^2) non-preemptive priority queue, written directly from the definition."""
    n = len(a)
    done = np.zeros(n, dtype=bool)
    comp = np.empty(n)
    t = -math.inf
    for _ in range(n):
        waiting = [k for k in range(n) if not done[k] and a[k] <= t]
        if not waiting:
            t = min(a[k] for k in range(n) if not done[k])
            waiting = [k for k in range(n) if not done[k] and a[k] <= t]
        k = min(waiting, key=lambda k: (p[k], a[k], k))
        t += s[k]
        comp[k] = t
        done[k] = True
    return comp


def _sjf_theory(sizes, probs, lam):
    """Per-size mean wait for non-preemptive SJF in M/G/1 (Cobham 1954; Phipps 1956)."""
    es2 = probs @ sizes**2
    rho_le = lam * np.cumsum(probs * sizes)       # rho(x)
    rho_lt = np.concatenate(([0.0], rho_le[:-1]))  # rho(x-)
    return lam * es2 / (2 * (1 - rho_lt) * (1 - rho_le))


# --------------------------------------------------------------------------------------
# simulate_queue correctness
# --------------------------------------------------------------------------------------
def test_matches_reference_with_ties():
    rng = np.random.default_rng(0)
    for trial in range(300):
        n = int(rng.integers(1, 40))
        a = rng.integers(0, 3 * n + 1, size=n).astype(float)  # unsorted, with ties
        s = rng.integers(0, 6, size=n).astype(float)          # includes zero service
        p = rng.integers(0, 4, size=n).astype(float)          # heavy priority ties
        if trial % 3 == 0:
            p = s.copy()
        np.testing.assert_array_equal(simulate_queue(a, s, p), _reference_queue(a, s, p))


def test_fcfs_matches_lindley_recursion():
    rng = np.random.default_rng(1)
    n = 5000
    a = np.cumsum(rng.exponential(1.0, size=n))
    s = rng.exponential(0.9, size=n)
    comp = simulate_queue(a, s, a)
    expected = np.empty(n)
    t = -math.inf
    for k in range(n):  # Lindley (1952): C_k = max(C_{k-1}, A_k) + S_k
        t = max(t, a[k]) + s[k]
        expected[k] = t
    np.testing.assert_array_equal(comp, expected)


def test_schedule_is_feasible_and_work_conserving():
    rng = np.random.default_rng(2)
    n = 3000
    a = np.cumsum(rng.exponential(1.0, size=n))
    s = rng.lognormal(-0.5, 1.0, size=n)
    makespans = []
    for p in (a, s, -s, rng.random(n)):
        comp = simulate_queue(a, s, p)
        start = comp - s
        assert np.all(start >= a - 1e-9)
        order = np.argsort(start)
        assert np.all(start[order][1:] >= comp[order][:-1] - 1e-9)  # one job at a time
        makespans.append(comp.max())
    # Every work-conserving policy has the same busy periods, hence the same makespan.
    np.testing.assert_allclose(makespans, makespans[0], rtol=1e-12)


def test_batch_regret_identity_end_to_end():
    """All requests present at t=0: simulated excess over SJF equals the metric's regret."""
    rng = np.random.default_rng(3)
    n = 500
    L = rng.integers(1, 80, size=n).astype(float)
    zeros = np.zeros(n)
    best = simulate_queue(zeros, L, L).sum()
    i, j = np.triu_indices(n, k=1)
    W = np.abs(L[i] - L[j]).sum()

    s = L + rng.normal(0, 20, size=n)  # distinct scores
    excess = simulate_queue(zeros, L, s).sum() - best
    assert excess / (W / 2) == pytest.approx(M.normalized_batch_regret(L, s), rel=1e-12)

    # Tied scores: the simulator breaks ties by input index; averaging over the input order
    # and its reverse gives the expected excess under random tie breaking.
    s_tied = np.floor(L / 10)
    up = simulate_queue(zeros, L, s_tied).sum() - best
    down = simulate_queue(zeros, L[::-1], s_tied[::-1]).sum() - best
    assert ((up + down) / 2) / (W / 2) == pytest.approx(
        M.normalized_batch_regret(L, s_tied), rel=1e-12)


def test_validation():
    with pytest.raises(ValueError):
        simulate_queue([0.0, 1.0], [1.0], [0.0, 1.0])
    with pytest.raises(ValueError):
        simulate_queue([0.0], [-1.0], [0.0])
    with pytest.raises(ValueError):
        simulate_queue([0.0], [1.0], [np.nan])
    assert simulate_queue([], [], []).shape == (0,)


# --------------------------------------------------------------------------------------
# Queueing theory
# --------------------------------------------------------------------------------------
def test_fcfs_mean_wait_matches_pollaczek_khinchine():
    """M/G/1 FCFS with lognormal service at rho = 0.7 (sd of the estimate is about 0.8%)."""
    rng = np.random.default_rng(2025)
    n, rho, sigma = 2_000_000, 0.7, 1.0
    s = rng.lognormal(-sigma**2 / 2, sigma, size=n)  # E[S] = 1, E[S^2] = exp(sigma^2)
    lam = rho
    a = np.cumsum(rng.exponential(1 / lam, size=n))
    wait = simulate_queue(a, s, a) - a - s
    warm = n // 50
    theory = lam * math.exp(sigma**2) / (2 * (1 - rho))
    assert wait[warm:].mean() == pytest.approx(theory, rel=0.05)


def test_sjf_matches_cobham_phipps_formula():
    """Non-preemptive SJF with true sizes on a discrete size distribution at rho = 0.8."""
    rng = np.random.default_rng(2026)
    sizes = np.array([1.0, 2.0, 4.0, 8.0, 16.0])
    probs = np.array([0.35, 0.25, 0.20, 0.12, 0.08])
    n, rho = 2_000_000, 0.8
    lam = rho / (probs @ sizes)
    cls = rng.choice(sizes.size, size=n, p=probs)
    s = sizes[cls]
    a = np.cumsum(rng.exponential(1 / lam, size=n))
    wait = simulate_queue(a, s, s) - a - s
    warm = n // 50
    wait, cls = wait[warm:], cls[warm:]

    theory = _sjf_theory(sizes, probs, lam)
    per_class = np.bincount(cls, weights=wait, minlength=sizes.size) / np.bincount(cls)
    np.testing.assert_allclose(per_class, theory, rtol=0.04)
    assert wait.mean() == pytest.approx(probs @ theory, rel=0.02)
    # Sanity: SJF beats FCFS (Pollaczek-Khinchine) on mean wait at this load.
    assert probs @ theory < lam * (probs @ sizes**2) / (2 * (1 - rho))


# --------------------------------------------------------------------------------------
# run_experiment
# --------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def pool():
    rng = np.random.default_rng(42)
    L = np.maximum(1, np.round(rng.lognormal(4.0, 1.0, size=800))).astype(np.int64)
    scores = {
        "monotone": 2.0 * L + 1.0,                 # same order as the oracle
        "constant": np.zeros(L.size),              # all ties -> arrival order
        "noisy": np.log(L) + rng.normal(0, 0.7, size=L.size),
    }
    return L, scores


@pytest.fixture(scope="module")
def small_df(pool):
    L, scores = pool
    return run_experiment(L, scores, loads=[0.5, 0.9], n_requests=3000, n_seeds=6, seed=1)


def test_run_experiment_schema(small_df):
    df = small_df
    assert list(df.columns) == RESULT_COLUMNS
    assert len(df) == 5 * 2 * 6
    assert set(df["method"]) == {"fcfs", "oracle", "monotone", "constant", "noisy"}
    assert not df.duplicated(["method", "load", "seed"]).any()
    assert set(df["seed"]) == set(range(6))
    assert (df["mean_norm_latency"] >= 1.0).all()
    assert (df["p50_latency"] <= df["p90_latency"]).all()
    assert (df["p90_latency"] <= df["p99_latency"]).all()


def test_run_experiment_common_random_numbers(small_df):
    """Identical requests and arrivals per (load, seed): equivalent priorities give equal rows."""
    df = small_df.set_index(["load", "seed", "method"]).sort_index()
    metrics = RESULT_COLUMNS[3:]
    for alias, builtin in [("monotone", "oracle"), ("constant", "fcfs")]:
        a = df.xs(alias, level="method")[metrics]
        b = df.xs(builtin, level="method")[metrics]
        pd.testing.assert_frame_equal(a, b)


def test_run_experiment_policy_ordering(small_df):
    wide = small_df.pivot_table(index=["load", "seed"], columns="method", values="mean_latency")
    assert (wide["oracle"] <= wide["fcfs"]).all()
    high = wide.loc[0.9].mean()
    assert high["oracle"] < high["noisy"] < high["fcfs"]


def test_run_experiment_reproducible_and_scales(pool):
    L, scores = pool
    kw = dict(loads=[0.7], n_requests=1000, n_seeds=2)
    base = run_experiment(L, scores, seed=3, **kw)
    pd.testing.assert_frame_equal(base, run_experiment(L, scores, seed=3, **kw))
    assert not base.equals(run_experiment(L, scores, seed=4, **kw))
    # Doubling time per token doubles every latency and leaves normalized latency unchanged.
    doubled = run_experiment(L, scores, seed=3, time_per_token=2.0, **kw)
    time_cols = ["mean_latency", "p50_latency", "p90_latency", "p99_latency", "mean_wait"]
    np.testing.assert_allclose(doubled[time_cols], 2 * base[time_cols], rtol=1e-12)
    np.testing.assert_allclose(doubled["mean_norm_latency"], base["mean_norm_latency"], rtol=1e-12)


def test_run_experiment_load_calibration_matches_theory(pool):
    """Resampling the pool gives a discrete service law, so P-K and Cobham-Phipps apply."""
    L, _ = pool
    rho = 0.5
    df = run_experiment(L, {}, loads=[rho], n_requests=20000, n_seeds=10, seed=0)
    sizes, counts = np.unique(L.astype(float), return_counts=True)
    probs = counts / counts.sum()
    lam = rho / (probs @ sizes)
    pk = lam * (probs @ sizes**2) / (2 * (1 - rho))
    sjf = probs @ _sjf_theory(sizes, probs, lam)
    got = df.groupby("method")["mean_wait"].mean()
    assert got["fcfs"] == pytest.approx(pk, rel=0.08)
    assert got["oracle"] == pytest.approx(sjf, rel=0.08)


def test_run_experiment_validation(pool):
    L, scores = pool
    with pytest.raises(ValueError, match="reserved"):
        run_experiment(L, {"oracle": L}, loads=[0.5], n_requests=10, n_seeds=1)
    with pytest.raises(ValueError):
        run_experiment(L, {"bad": np.zeros(3)}, loads=[0.5], n_requests=10, n_seeds=1)
    with pytest.raises(ValueError):
        run_experiment(np.r_[L, 0], {}, loads=[0.5], n_requests=10, n_seeds=1)


# --------------------------------------------------------------------------------------
# paired_bootstrap_ci
# --------------------------------------------------------------------------------------
def _toy_df(values_a, values_b, load=0.8):
    m = len(values_a)
    return pd.DataFrame({
        "method": ["a"] * m + ["b"] * m,
        "load": [load] * (2 * m),
        "seed": list(range(m)) * 2,
        "mean_latency": list(values_a) + list(values_b),
    })


def test_bootstrap_constant_shift_is_exact():
    rng = np.random.default_rng(0)
    b = rng.uniform(50, 150, size=20)
    out = paired_bootstrap_ci(_toy_df(b - 5.0, b), "a", "b", load=0.8)
    assert out["mean_diff"] == pytest.approx(-5.0)
    assert out["lo"] == pytest.approx(-5.0) and out["hi"] == pytest.approx(-5.0)
    assert out["rel_diff"] == pytest.approx(-5.0 / b.mean())
    assert out["n_seeds"] == 20
    zero = paired_bootstrap_ci(_toy_df(b, b), "a", "b", load=0.8)
    assert zero["mean_diff"] == zero["lo"] == zero["hi"] == 0.0


def test_bootstrap_pairs_by_seed_and_is_reproducible():
    rng = np.random.default_rng(1)
    b = rng.uniform(50, 150, size=20)
    a = b * 0.9 + rng.normal(0, 1, size=20)
    df = _toy_df(a, b)
    shuffled = df.sample(frac=1.0, random_state=0)  # row order must not matter
    out = paired_bootstrap_ci(df, "a", "b", load=0.8, seed=5)
    assert out == paired_bootstrap_ci(shuffled, "a", "b", load=0.8, seed=5)
    assert out["lo"] <= out["mean_diff"] <= out["hi"] < 0
    assert out["rel_lo"] <= out["rel_diff"] <= out["rel_hi"] < 0
    wide = paired_bootstrap_ci(df, "a", "b", load=0.8, alpha=0.01, seed=5)
    assert wide["lo"] <= out["lo"] and wide["hi"] >= out["hi"]


def test_bootstrap_on_experiment_output(small_df):
    out = paired_bootstrap_ci(small_df, "oracle", "fcfs", load=0.9, n_boot=2000)
    assert out["hi"] < 0 and out["n_seeds"] == 6
    with pytest.raises(ValueError):
        paired_bootstrap_ci(small_df, "oracle", "missing", load=0.9)
    with pytest.raises(ValueError):
        paired_bootstrap_ci(small_df, "oracle", "fcfs", load=0.3)
