"""Ranking metrics for response-length prediction.

Conventions: ``lengths`` are true response lengths (integer token counts) and ``scores``
are model outputs where a HIGHER score means a LONGER predicted response. A scheduler
serves the lowest score first, so a pair (i, j) with L_i < L_j is ordered correctly when
s_i < s_j. Pairs with equal lengths carry no ordering information and are ignored; pairs
with tied scores count as half correct, which is the expected outcome of breaking the tie
uniformly at random.

Batch-regret identity
---------------------
Serve a batch of n requests, all present at time 0, one at a time in some order. A request
completes after its own service plus the service of everything served before it, so

    total completion time = sum_i L_i + sum_{pairs {i, j}} L_(whichever of i, j goes first).

Shortest-first (the SPT rule, optimal for total completion time on one server; Smith 1956)
puts the shorter request first in every pair, so each pair contributes min(L_i, L_j). Any
other order pays max(L_i, L_j) instead on each misordered pair, hence

    total(order) - total(shortest-first) = sum_{misordered pairs} |L_i - L_j|.

This is exactly the quantity the length-gap-weighted pairwise accuracy measures. A uniformly
random order misorders each pair with probability 1/2, so its expected excess is half the
total gap W = sum_{pairs} |L_i - L_j|. ``normalized_batch_regret`` divides the excess by
that random-order baseline: 0 for the oracle, 1 for a random order, 2 for the reversed order.

Efficient computation
---------------------
Because each pair is weighted by a quantity that is LINEAR in the lengths, the weighted
sum over pairs collapses to a sum over items once ranks are known:

    sum_{pairs} (L_j - L_i) * sign(s_j - s_i) = sum_k L_k * (#{s < s_k} - #{s > s_k}),

so the weighted accuracy needs only a sort, i.e. O(n log n), with no pair enumeration;
ties in either variable are handled exactly because #{s < s_k} - #{s > s_k} equals
2 * midrank_k - n - 1. The right-hand side is 2n times the covariance between L and the
mid-rank of s, which makes 2 * weighted_pairwise_accuracy - 1 = cov(L, rank s) / cov(L, rank L),
the Gini correlation Gamma(L, s) of Schechtman and Yitzhaki (1987). The unweighted pairwise accuracy needs a discordant-pair count, done with
an O(n log^2 n) vectorized inversion counter in the spirit of Knight (1966).

References
----------
- W. E. Smith (1956). Various optimizers for single-stage production. Naval Research
  Logistics Quarterly 3(1-2):59-66.
- E. Schechtman and S. Yitzhaki (1987). A measure of association based on Gini's mean
  difference. Communications in Statistics - Theory and Methods 16(1):207-231.
- W. R. Knight (1966). A computer method for calculating Kendall's tau with ungrouped data.
  Journal of the American Statistical Association 61(314):436-439.
- M. G. Kendall (1945). The treatment of ties in ranking problems. Biometrika 33(3):239-251.
"""
from __future__ import annotations

import operator
import warnings

import numpy as np
from scipy import stats

__all__ = [
    "kendall_tau_b",
    "spearman",
    "pairwise_accuracy",
    "weighted_pairwise_accuracy",
    "normalized_batch_regret",
    "summarize",
]

# Largest integer magnitude for which float64 is exact; integer-valued float lengths below
# this are converted to int64 so that the pair sums are computed exactly.
_FLOAT_INT_LIMIT = 2.0**53
# Headroom bound for int64 dot products (2^62 leaves a factor of two of slack).
_INT64_SAFE = 2.0**62


# --------------------------------------------------------------------------------------
# Input handling
# --------------------------------------------------------------------------------------
def _validate(lengths, scores) -> tuple[np.ndarray, np.ndarray]:
    """Return (lengths, scores) as 1-D arrays; lengths as int64 when integer-valued."""
    L = np.asarray(lengths)
    s = np.asarray(scores, dtype=np.float64)
    if L.ndim != 1 or s.ndim != 1:
        raise ValueError("lengths and scores must be 1-D arrays")
    if L.shape != s.shape:
        raise ValueError(f"lengths and scores differ in shape: {L.shape} vs {s.shape}")
    if not np.all(np.isfinite(s)):
        raise ValueError("scores must be finite")
    if np.issubdtype(L.dtype, np.integer) or L.dtype == np.bool_:
        return L.astype(np.int64, copy=False), s
    L = L.astype(np.float64, copy=False)
    if not np.all(np.isfinite(L)):
        raise ValueError("lengths must be finite")
    if L.size and np.all(L == np.round(L)) and np.max(np.abs(L)) < _FLOAT_INT_LIMIT:
        return L.astype(np.int64), s
    return L, s


def _rank_balance(x: np.ndarray) -> np.ndarray:
    """For each item k, #{x < x_k} - #{x > x_k} (equals 2 * midrank_k - n - 1)."""
    xs = np.sort(x)
    left = np.searchsorted(xs, x, side="left")
    right = np.searchsorted(xs, x, side="right")
    return (left + right - x.size).astype(np.int64)


def _dot(L: np.ndarray, d: np.ndarray):
    """sum_k L_k * d_k, exact (Python int) for integer L, float64 otherwise."""
    if L.dtype.kind == "f":
        return float(np.dot(L, d.astype(np.float64)))
    bound = float(np.abs(L).astype(np.float64).sum()) * float(np.abs(d).max(initial=0))
    if bound < _INT64_SAFE:
        return int(np.dot(L, d))
    # Arbitrary-precision fallback; only reached for astronomically large inputs.
    return sum(map(operator.mul, L.tolist(), d.tolist()))


def _tied_pairs_sorted(*sorted_keys: np.ndarray) -> int:
    """Number of pairs that agree on every key, given arrays sorted jointly by those keys."""
    n = sorted_keys[0].size
    if n < 2:
        return 0
    change = np.zeros(n - 1, dtype=bool)
    for k in sorted_keys:
        change |= k[1:] != k[:-1]
    bounds = np.concatenate(([0], np.flatnonzero(change) + 1, [n]))
    runs = np.diff(bounds).astype(np.int64)
    return int(np.sum(runs * (runs - 1) // 2))


def _count_inversions(a: np.ndarray) -> int:
    """Count pairs i < j with a_i > a_j for a non-negative integer array.

    Vectorized bitwise decomposition: a strict inversion is counted exactly once, at the
    most significant bit where a_i and a_j differ. For each bit b, group elements by the
    bits above b (a stable sort keeps index order inside each group) and, for every element
    whose bit b is 0, count the earlier elements of its group whose bit b is 1. Cost is
    O(n log n) per bit and O(log n) bits for dense ranks.
    """
    n = a.size
    if n < 2:
        return 0
    a = a.astype(np.int64, copy=False)
    total = 0
    for b in range(int(a.max()).bit_length() - 1, -1, -1):
        prefix = a >> (b + 1)
        order = np.argsort(prefix, kind="stable")
        p = prefix[order]
        bits = (a[order] >> b) & 1
        ones_before = np.cumsum(bits) - bits  # ones strictly before each position
        new_group = np.empty(n, dtype=bool)
        new_group[0] = True
        new_group[1:] = p[1:] != p[:-1]
        group_start = np.flatnonzero(new_group)
        group_id = np.cumsum(new_group) - 1
        in_group = ones_before - ones_before[group_start][group_id]
        total += int(in_group[bits == 0].sum())
    return total


def _weighted_terms(L: np.ndarray, s: np.ndarray):
    """Return (S, W): S = sum_pairs (L_j - L_i) sign(s_j - s_i), W = sum_pairs |L_i - L_j|.

    With C, D, T the length-gap mass of concordant, discordant and score-tied pairs,
    W = C + D + T and S = C - D, so the weighted accuracy (C + T/2) / W = (W + S) / (2W).
    """
    W = _dot(L, _rank_balance(L))
    S = _dot(L, _rank_balance(s))
    return S, W


# --------------------------------------------------------------------------------------
# Public metrics
# --------------------------------------------------------------------------------------
def kendall_tau_b(lengths, scores) -> float:
    """Kendall's tau-b between true lengths and scores (Kendall 1945; scipy, O(n log n)).

    Returns NaN when either input is constant.
    """
    L, s = _validate(lengths, scores)
    if L.size < 2:
        return float("nan")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return float(stats.kendalltau(L, s, variant="b").statistic)


def spearman(lengths, scores) -> float:
    """Spearman rank correlation between true lengths and scores (NaN if either is constant)."""
    L, s = _validate(lengths, scores)
    if L.size < 2:
        return float("nan")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return float(stats.spearmanr(L, s).statistic)


def pairwise_accuracy(lengths, scores) -> float:
    """Fraction of pairs with L_i != L_j that the scores order correctly; score ties count 0.5.

    Sort by (length, score) and count discordant pairs as inversions of the score sequence
    (Knight 1966). Pairs with equal length are sorted by score within their block and so
    never form strict inversions. With P the number of length-distinct pairs, D the
    discordant pairs and T the length-distinct pairs with tied scores, the accuracy is
    (P - D - T + T/2) / P. Returns NaN when all lengths are equal.
    """
    L, s = _validate(lengths, scores)
    n = L.size
    if n < 2:
        return float("nan")
    order = np.lexsort((s, L))
    Ls, ss = L[order], s[order]
    n_pairs = n * (n - 1) // 2
    ties_L = _tied_pairs_sorted(Ls)
    ties_Ls = _tied_pairs_sorted(Ls, ss)
    ties_s = _tied_pairs_sorted(np.sort(s))
    P = n_pairs - ties_L
    if P == 0:
        return float("nan")
    T = ties_s - ties_Ls
    _, dense = np.unique(ss, return_inverse=True)
    D = _count_inversions(dense.ravel())
    return (2 * P - 2 * D - T) / (2 * P)


def weighted_pairwise_accuracy(lengths, scores) -> float:
    """Pairwise accuracy with each pair weighted by its length gap |L_i - L_j|.

    Equals 1 - (expected excess batch completion time) / W, where the excess is the extra
    total completion time of serving a one-at-a-time batch in score order (ties broken at
    random) instead of shortest-first, and W = sum_{pairs} |L_i - L_j| (see module
    docstring for the identity). Pairs with equal lengths have zero weight; tied scores
    count 0.5.

    Computed in O(n log n) from mid-rank balances, using
    sum_{pairs} (L_j - L_i) sign(s_j - s_i) = sum_k L_k (#{s < s_k} - #{s > s_k}).
    Exact (integer arithmetic) when lengths are integer-valued. Returns NaN when all
    lengths are equal.
    """
    L, s = _validate(lengths, scores)
    if L.size < 2:
        return float("nan")
    S, W = _weighted_terms(L, s)
    if W == 0:
        return float("nan")
    return (W + S) / (2 * W)


def normalized_batch_regret(lengths, scores) -> float:
    """Excess total completion time of a score-ordered batch relative to a random order.

    For a batch served one at a time, total completion time = sum_i L_i +
    sum_{pairs} L_(first of pair), so any order exceeds shortest-first by exactly the sum of
    |L_i - L_j| over misordered pairs (score ties count half, the expectation under random
    tie breaking). Dividing by the expected excess of a uniformly random order, W / 2 with
    W = sum_{pairs} |L_i - L_j|, gives

        normalized_batch_regret = 2 * (1 - weighted_pairwise_accuracy),

    which is 0 for the oracle order, 1 for a random order and 2 for the reversed order.
    """
    L, s = _validate(lengths, scores)
    if L.size < 2:
        return float("nan")
    S, W = _weighted_terms(L, s)
    if W == 0:
        return float("nan")
    return (W - S) / W


def summarize(lengths, scores) -> dict:
    """All ranking metrics in one dict (keys: kendall_tau_b, spearman, pairwise_acc,
    weighted_pairwise_acc, normalized_batch_regret, n)."""
    L, s = _validate(lengths, scores)
    return {
        "kendall_tau_b": kendall_tau_b(L, s),
        "spearman": spearman(L, s),
        "pairwise_acc": pairwise_accuracy(L, s),
        "weighted_pairwise_acc": weighted_pairwise_accuracy(L, s),
        "normalized_batch_regret": normalized_batch_regret(L, s),
        "n": int(L.size),
    }


# --------------------------------------------------------------------------------------
# O(n^2) reference implementations (used by the tests)
# --------------------------------------------------------------------------------------
def _pair_masks(lengths, scores):
    L, s = _validate(lengths, scores)
    n = L.size
    upper = np.triu(np.ones((n, n), dtype=bool), k=1)  # each unordered pair once (i < j)
    dL = L[None, :] - L[:, None]  # L_j - L_i
    ds = s[None, :] - s[:, None]
    valid = upper & (dL != 0)
    correct = valid & (ds != 0) & (np.sign(dL) == np.sign(ds))
    tied = valid & (ds == 0)
    return L, dL, valid, correct, tied


def _exact_sum(x: np.ndarray):
    """Sum that is exact for integer arrays regardless of magnitude."""
    if x.dtype.kind == "f":
        return float(np.sum(x))
    if x.size and float(np.abs(x).max()) * x.size >= _INT64_SAFE:
        return int(np.sum(x.astype(object)))
    return int(np.sum(x))


def _weighted_pairwise_accuracy_bruteforce(lengths, scores) -> float:
    """Literal O(n^2) definition of :func:`weighted_pairwise_accuracy` (for testing)."""
    L, dL, valid, correct, tied = _pair_masks(lengths, scores)
    if L.size < 2:
        return float("nan")
    w = np.abs(dL)
    total = _exact_sum(w[valid])
    if total == 0:
        return float("nan")
    return (2 * _exact_sum(w[correct]) + _exact_sum(w[tied])) / (2 * total)


def _pairwise_accuracy_bruteforce(lengths, scores) -> float:
    """Literal O(n^2) definition of :func:`pairwise_accuracy` (for testing)."""
    L, _, valid, correct, tied = _pair_masks(lengths, scores)
    n_valid = int(valid.sum())
    if n_valid == 0:
        return float("nan")
    return (2 * int(correct.sum()) + int(tied.sum())) / (2 * n_valid)
