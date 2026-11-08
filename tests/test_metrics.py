"""Tests for lenrank.metrics: exactness against O(n^2) references, edge cases, speed."""
from __future__ import annotations

import time

import numpy as np
import pytest
from scipy import stats

from lenrank import metrics as M


def _random_case(rng: np.random.Generator, n: int, kind: str):
    """Integer lengths with heavy ties plus scores of several tie structures."""
    L = rng.integers(1, int(rng.integers(2, 12)), size=n)
    if kind == "int_ties":  # e.g. a prompt-length baseline: few distinct integer scores
        s = rng.integers(0, int(rng.integers(1, 8)), size=n).astype(float)
    elif kind == "continuous":
        s = rng.normal(size=n)
    elif kind == "correlated":
        s = (L + rng.integers(-3, 4, size=n)).astype(float)
    else:
        raise ValueError(kind)
    return L, s


def _pair_counts_bruteforce(L, s):
    """(concordant, discordant, ties in L, ties in s, total pairs) by enumeration."""
    i, j = np.triu_indices(len(L), k=1)
    dL, ds = np.sign(L[j] - L[i]), np.sign(s[j] - s[i])
    prod = dL * ds
    return (int((prod > 0).sum()), int((prod < 0).sum()), int((dL == 0).sum()),
            int((ds == 0).sum()), len(i))


# --------------------------------------------------------------------------------------
# Exactness against brute force
# --------------------------------------------------------------------------------------
@pytest.mark.parametrize("kind", ["int_ties", "continuous", "correlated"])
def test_weighted_matches_bruteforce_exactly(kind):
    rng = np.random.default_rng(123)
    for n in [2, 3, 5, 17, 64, 250]:
        for _ in range(15):
            L, s = _random_case(rng, n, kind)
            fast = M.weighted_pairwise_accuracy(L, s)
            ref = M._weighted_pairwise_accuracy_bruteforce(L, s)
            if np.isnan(ref):
                assert np.isnan(fast)
            else:
                assert fast == ref  # same rational number, correctly rounded


@pytest.mark.parametrize("kind", ["int_ties", "continuous", "correlated"])
def test_pairwise_matches_bruteforce_exactly(kind):
    rng = np.random.default_rng(7)
    for n in [2, 3, 5, 17, 64, 250]:
        for _ in range(15):
            L, s = _random_case(rng, n, kind)
            fast = M.pairwise_accuracy(L, s)
            ref = M._pairwise_accuracy_bruteforce(L, s)
            if np.isnan(ref):
                assert np.isnan(fast)
            else:
                assert fast == ref


@pytest.mark.parametrize("kind", ["int_ties", "continuous", "correlated"])
def test_large_n_matches_bruteforce(kind):
    rng = np.random.default_rng(2024)
    L, s = _random_case(rng, 2000, kind)
    assert M.weighted_pairwise_accuracy(L, s) == M._weighted_pairwise_accuracy_bruteforce(L, s)
    assert M.pairwise_accuracy(L, s) == M._pairwise_accuracy_bruteforce(L, s)


def test_realistic_lengths_with_integer_score_ties():
    """Heavy-tailed lengths scored by a prompt-length-like integer predictor."""
    rng = np.random.default_rng(5)
    n = 2000
    prompt_len = rng.integers(1, 40, size=n)
    L = np.maximum(1, np.round(rng.lognormal(4 + 0.02 * prompt_len, 1.0))).astype(np.int64)
    s = prompt_len.astype(float)
    assert M.weighted_pairwise_accuracy(L, s) == M._weighted_pairwise_accuracy_bruteforce(L, s)
    assert M.pairwise_accuracy(L, s) == M._pairwise_accuracy_bruteforce(L, s)


def test_float_lengths_match_bruteforce():
    rng = np.random.default_rng(11)
    for n in [10, 300]:
        L = rng.lognormal(3, 1, size=n)
        L[: n // 3] = L[0]  # some exact ties in non-integer lengths
        s = rng.integers(0, 5, size=n).astype(float)
        assert M.weighted_pairwise_accuracy(L, s) == pytest.approx(
            M._weighted_pairwise_accuracy_bruteforce(L, s), rel=1e-12)
        assert M.pairwise_accuracy(L, s) == M._pairwise_accuracy_bruteforce(L, s)


def test_integer_valued_float_lengths_take_exact_path():
    rng = np.random.default_rng(3)
    L = rng.integers(1, 50, size=500)
    s = rng.integers(0, 10, size=500).astype(float)
    assert M.weighted_pairwise_accuracy(L.astype(float), s) == M.weighted_pairwise_accuracy(L, s)


def test_huge_lengths_use_overflow_safe_arithmetic():
    rng = np.random.default_rng(9)
    L = rng.integers(2**50, 2**52, size=400)  # sum of pair gaps far exceeds int64
    s = rng.integers(0, 6, size=400).astype(float)
    assert M.weighted_pairwise_accuracy(L, s) == M._weighted_pairwise_accuracy_bruteforce(L, s)


def test_count_inversions_matches_bruteforce():
    rng = np.random.default_rng(0)
    for n in [0, 1, 2, 9, 100, 777]:
        a = rng.integers(0, max(1, n // 3) + 1, size=n)
        i, j = np.triu_indices(n, k=1)
        assert M._count_inversions(a) == int((a[i] > a[j]).sum())


# --------------------------------------------------------------------------------------
# Known values and identities
# --------------------------------------------------------------------------------------
def test_perfect_reversed_constant():
    rng = np.random.default_rng(1)
    L = rng.integers(1, 100, size=500)
    for f in (M.weighted_pairwise_accuracy, M.pairwise_accuracy):
        assert f(L, L.astype(float)) == 1.0
        assert f(L, -L.astype(float)) == 0.0
        assert f(L, np.zeros(L.size)) == 0.5
    assert M.normalized_batch_regret(L, L) == 0.0
    assert M.normalized_batch_regret(L, -L) == 2.0
    assert M.normalized_batch_regret(L, np.ones(L.size)) == 1.0
    assert M.kendall_tau_b(L, L) == pytest.approx(1.0)
    assert M.spearman(L, -L) == pytest.approx(-1.0)


def test_regret_equals_two_times_one_minus_weighted_accuracy():
    rng = np.random.default_rng(4)
    L, s = _random_case(rng, 1000, "int_ties")
    wpa = M.weighted_pairwise_accuracy(L, s)
    assert M.normalized_batch_regret(L, s) == pytest.approx(2 * (1 - wpa), rel=1e-14)


def test_invariant_to_monotone_score_transforms():
    rng = np.random.default_rng(8)
    L, s = _random_case(rng, 3000, "correlated")
    for g in (lambda x: 3 * x + 7, np.exp, lambda x: x**3):
        assert M.weighted_pairwise_accuracy(L, g(s)) == M.weighted_pairwise_accuracy(L, s)
        assert M.pairwise_accuracy(L, g(s)) == M.pairwise_accuracy(L, s)


def test_batch_regret_identity_direct():
    """Score-ordered batch total completion time minus SPT = sum of misordered gaps."""
    rng = np.random.default_rng(6)
    n = 400
    L = rng.integers(1, 60, size=n)
    s = L + rng.normal(0, 15, size=n)  # distinct scores, so the order is deterministic
    total = lambda order: int(np.cumsum(L[order]).sum())
    excess = total(np.argsort(s)) - total(np.argsort(L))
    i, j = np.triu_indices(n, k=1)
    W = int(np.abs(L[i] - L[j]).sum())
    misordered = (L[i] - L[j]) * (s[i] - s[j]) < 0
    assert excess == int(np.abs(L[i] - L[j])[misordered].sum())
    assert M.normalized_batch_regret(L, s) == pytest.approx(excess / (W / 2), rel=1e-14)


def test_tied_scores_equal_expected_regret_under_random_tie_break():
    """With ties, the metric is the average of the two opposite tie-breaking orders."""
    rng = np.random.default_rng(10)
    n = 300
    L = rng.integers(1, 30, size=n)
    s = (L // 7).astype(float)  # coarse, heavily tied but informative scores
    total = lambda order: int(np.cumsum(L[order]).sum())
    best = total(np.argsort(L))
    idx = np.arange(n)
    up = total(np.lexsort((idx, s))) - best      # ties broken by index
    down = total(np.lexsort((-idx, s))) - best   # ties broken by reversed index
    i, j = np.triu_indices(n, k=1)
    W = int(np.abs(L[i] - L[j]).sum())
    assert M.normalized_batch_regret(L, s) == pytest.approx(((up + down) / 2) / (W / 2), rel=1e-14)


def test_kendall_and_spearman_wrappers():
    rng = np.random.default_rng(12)
    L, s = _random_case(rng, 400, "int_ties")
    nc, nd, tL, ts, n0 = _pair_counts_bruteforce(L, s)
    tau_b = (nc - nd) / np.sqrt((n0 - tL) * (n0 - ts))
    assert M.kendall_tau_b(L, s) == pytest.approx(tau_b, rel=1e-12)
    rho = np.corrcoef(stats.rankdata(L), stats.rankdata(s))[0, 1]
    assert M.spearman(L, s) == pytest.approx(rho, rel=1e-12)
    # Unweighted pairwise accuracy from the same counts.
    assert M.pairwise_accuracy(L, s) == pytest.approx((nc + 0.5 * (n0 - tL - nc - nd)) / (n0 - tL))


def test_summarize_keys_and_values():
    rng = np.random.default_rng(13)
    L, s = _random_case(rng, 200, "correlated")
    out = M.summarize(L, s)
    assert set(out) == {"kendall_tau_b", "spearman", "pairwise_acc", "weighted_pairwise_acc",
                        "normalized_batch_regret", "n"}
    assert out["n"] == 200
    assert out["weighted_pairwise_acc"] == M.weighted_pairwise_accuracy(L, s)
    assert all(isinstance(v, float) for k, v in out.items() if k != "n")


# --------------------------------------------------------------------------------------
# Degenerate inputs and validation
# --------------------------------------------------------------------------------------
def test_undefined_cases_return_nan():
    assert np.isnan(M.weighted_pairwise_accuracy([5, 5, 5], [1.0, 2.0, 3.0]))
    assert np.isnan(M.pairwise_accuracy([5, 5, 5], [1.0, 2.0, 3.0]))
    assert np.isnan(M.normalized_batch_regret([3], [1.0]))
    assert np.isnan(M.kendall_tau_b([1, 2, 3], [1.0, 1.0, 1.0]))
    assert np.isnan(M.spearman([1, 2, 3], [1.0, 1.0, 1.0]))
    out = M.summarize([], [])
    assert out["n"] == 0 and np.isnan(out["weighted_pairwise_acc"])


def test_input_validation():
    with pytest.raises(ValueError):
        M.weighted_pairwise_accuracy([1, 2, 3], [1.0, 2.0])
    with pytest.raises(ValueError):
        M.pairwise_accuracy([1, 2], [np.nan, 1.0])
    with pytest.raises(ValueError):
        M.summarize(np.ones((2, 2)), np.ones((2, 2)))


# --------------------------------------------------------------------------------------
# Speed
# --------------------------------------------------------------------------------------
def test_speed_100k():
    rng = np.random.default_rng(14)
    n = 100_000
    L = np.maximum(1, np.round(rng.lognormal(5, 1, size=n))).astype(np.int64)
    s = rng.integers(0, 500, size=n).astype(float)  # many integer ties
    t0 = time.perf_counter()
    w = M.weighted_pairwise_accuracy(L, s)
    t1 = time.perf_counter()
    p = M.pairwise_accuracy(L, s)
    t2 = time.perf_counter()
    assert 0.45 < w < 0.55 and 0.45 < p < 0.55
    assert t1 - t0 < 2.0, f"weighted_pairwise_accuracy took {t1 - t0:.2f} s"
    assert t2 - t1 < 5.0, f"pairwise_accuracy took {t2 - t1:.2f} s"
