"""Gittins rank of a request from its predicted length distribution."""
from __future__ import annotations

import math
from bisect import bisect_right

import numpy as np
from scipy.special import ndtr

from lenrank import logt


def support_points(edges) -> np.ndarray:
    """Upper edges of the finite bins."""
    return np.asarray(edges, dtype=np.float64).reshape(-1)[1:].copy()


def merge_overflow(probs) -> np.ndarray:
    """Fold the overflow bin into the last finite bin."""
    p = np.asarray(probs, dtype=np.float64)
    out = p[:, :-1].copy()
    out[:, -1] += p[:, -1]
    return out


def _bins_from_cdf(cdf_at_edges: np.ndarray) -> np.ndarray:
    """Bin probabilities from the CDF at the bin edges."""
    below = np.concatenate([np.zeros((cdf_at_edges.shape[0], 1)), cdf_at_edges], axis=1)
    finite = np.diff(below, axis=1)
    return np.concatenate([finite, 1.0 - cdf_at_edges[:, -1:]], axis=1).clip(min=0.0)


def gaussian_bin_probs(mean, sigma, edges) -> np.ndarray:
    """Bin probabilities of a Gaussian over length."""
    mean = np.asarray(mean, dtype=np.float64).reshape(-1, 1)
    sigma = np.asarray(sigma, dtype=np.float64).reshape(-1, 1)
    e = np.asarray(edges, dtype=np.float64).reshape(1, -1)
    return _bins_from_cdf(ndtr((e[:, 1:] - mean) / sigma))


def logt_bin_probs(mu, sigma, edges) -> np.ndarray:
    """Bin probabilities of a log-t over length."""
    mu = np.asarray(mu, dtype=np.float64).reshape(-1, 1)
    sigma = np.asarray(sigma, dtype=np.float64).reshape(-1, 1)
    e = np.asarray(edges, dtype=np.float64).reshape(1, -1)
    return _bins_from_cdf(logt.cdf(mu, sigma, e[:, 1:]))


def lognormal_bin_probs(mu, sigma, edges) -> np.ndarray:
    """Bin probabilities of a log-normal over length."""
    mu = np.asarray(mu, dtype=np.float64).reshape(-1, 1)
    sigma = np.asarray(sigma, dtype=np.float64).reshape(-1, 1)
    e = np.asarray(edges, dtype=np.float64).reshape(1, -1)
    return _bins_from_cdf(ndtr((np.log(e[:, 1:]) - mu) / sigma))


def logt_mean_cvar(mu, sigma, cap: float, level: float = 0.9, grid_size: int = 400):
    """Mean and tail mean of a capped log-t length."""
    mean = logt.censored_mean(mu, sigma, cap)
    u = level + (1.0 - level) * (np.arange(grid_size) + 0.5) / grid_size
    tail = np.minimum(logt.quantiles(mu, sigma, u), float(cap))
    return mean, tail.mean(axis=1)


class GittinsTable:
    """Gittins ranks for a set of predicted distributions."""

    def __init__(self, probs, support, floor: float = 1e-9):
        p = np.asarray(probs, dtype=np.float64)
        x = np.asarray(support, dtype=np.float64).reshape(-1)
        if p.ndim != 2 or p.shape[1] != x.size or np.any(np.diff(x) <= 0) or np.any(p < 0):
            raise ValueError("probs must be [N, K] non-negative on K increasing support points")
        p = p / p.sum(axis=1, keepdims=True)
        if floor > 0:
            p = (1.0 - floor) * p + floor / x.size
        n, k = p.shape
        self.x = x
        self._x = x.tolist()
        self._exact = floor <= 0
        self.tail = np.zeros((n, k + 1))
        self.tail[:, :-1] = np.cumsum(p[:, ::-1], axis=1)[:, ::-1]
        self.head = np.zeros((n, k + 1))
        self.head[:, 1:] = np.cumsum(p * x, axis=1)

    def next_review(self, i: int, age: float) -> float:
        k = bisect_right(self._x, age)
        return self._x[k] if k < len(self._x) else math.inf

    def mean_left(self, i: int, age: float) -> float:
        """Expected tokens left for a request that has produced `age` tokens."""
        k = bisect_right(self._x, age)
        if k >= len(self._x):
            return 0.0
        alive = self.tail[i, k]
        if alive <= 0:
            return self._x[k] - age
        return float((self.head[i, -1] - self.head[i, k]) / alive) - age

    def rank(self, i: int, age: float, setup: float = 0.0) -> float:
        k = bisect_right(self._x, age)
        if k >= len(self._x):
            return 0.0
        tail = self.tail[i]
        alive = tail[k]
        if alive <= 0:
            return self._x[k] - age + setup
        later = tail[k + 1:]
        done = alive - later
        work = self.head[i, k + 1:] - self.head[i, k] + self.x[k:] * later + (setup - age) * alive
        if self._exact:
            ok = done > 0
            return float(np.min(work[ok] / done[ok]))
        return float(np.min(work / done))
