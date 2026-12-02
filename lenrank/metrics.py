"""Ranking metrics for response-length prediction."""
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

_FLOAT_INT_LIMIT = 2.0**53
_INT64_SAFE = 2.0**62


def _validate(lengths, scores) -> tuple[np.ndarray, np.ndarray]:
    """Check the inputs and return them as 1-D arrays."""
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
    """For each item, count of smaller values minus count of larger values."""
    xs = np.sort(x)
    left = np.searchsorted(xs, x, side="left")
    right = np.searchsorted(xs, x, side="right")
    return (left + right - x.size).astype(np.int64)


def _dot(L: np.ndarray, d: np.ndarray):
    """Dot product, exact for integer lengths."""
    if L.dtype.kind == "f":
        return float(np.dot(L, d.astype(np.float64)))
    bound = float(np.abs(L).astype(np.float64).sum()) * float(np.abs(d).max(initial=0))
    if bound < _INT64_SAFE:
        return int(np.dot(L, d))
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
    """Count pairs i < j with a_i > a_j for a non-negative integer array."""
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
        ones_before = np.cumsum(bits) - bits
        new_group = np.empty(n, dtype=bool)
        new_group[0] = True
        new_group[1:] = p[1:] != p[:-1]
        group_start = np.flatnonzero(new_group)
        group_id = np.cumsum(new_group) - 1
        in_group = ones_before - ones_before[group_start][group_id]
        total += int(in_group[bits == 0].sum())
    return total


def _weighted_terms(L: np.ndarray, s: np.ndarray):
    """Numerator and denominator of the weighted pairwise accuracy."""
    W = _dot(L, _rank_balance(L))
    S = _dot(L, _rank_balance(s))
    return S, W


def kendall_tau_b(lengths, scores) -> float:
    """Kendall's tau-b between true lengths and scores."""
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
    """Fraction of pairs with L_i != L_j that the scores order correctly; score ties count 0.5."""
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
    """Pairwise accuracy with each pair weighted by its length gap |L_i - L_j|."""
    L, s = _validate(lengths, scores)
    if L.size < 2:
        return float("nan")
    S, W = _weighted_terms(L, s)
    if W == 0:
        return float("nan")
    return (W + S) / (2 * W)


def normalized_batch_regret(lengths, scores) -> float:
    """Excess total completion time of a score-ordered batch relative to a random order."""
    L, s = _validate(lengths, scores)
    if L.size < 2:
        return float("nan")
    S, W = _weighted_terms(L, s)
    if W == 0:
        return float("nan")
    return (W - S) / W


def summarize(lengths, scores) -> dict:
    """All ranking metrics in one dict."""
    L, s = _validate(lengths, scores)
    return {
        "kendall_tau_b": kendall_tau_b(L, s),
        "spearman": spearman(L, s),
        "pairwise_acc": pairwise_accuracy(L, s),
        "weighted_pairwise_acc": weighted_pairwise_accuracy(L, s),
        "normalized_batch_regret": normalized_batch_regret(L, s),
        "n": int(L.size),
    }


def _pair_masks(lengths, scores):
    L, s = _validate(lengths, scores)
    n = L.size
    upper = np.triu(np.ones((n, n), dtype=bool), k=1)
    dL = L[None, :] - L[:, None]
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
    """Slow O(n^2) version of weighted_pairwise_accuracy, for tests."""
    L, dL, valid, correct, tied = _pair_masks(lengths, scores)
    if L.size < 2:
        return float("nan")
    w = np.abs(dL)
    total = _exact_sum(w[valid])
    if total == 0:
        return float("nan")
    return (2 * _exact_sum(w[correct]) + _exact_sum(w[tied])) / (2 * total)


def _pairwise_accuracy_bruteforce(lengths, scores) -> float:
    """Slow O(n^2) version of pairwise_accuracy, for tests."""
    L, _, valid, correct, tied = _pair_masks(lengths, scores)
    n_valid = int(valid.sum())
    if n_valid == 0:
        return float("nan")
    return (2 * int(correct.sum()) + int(tied.sum())) / (2 * n_valid)
