"""Log-t length distributions for the TIE baseline.

Zheng et al., "Scheduling LLM Inference with Uncertainty-Aware Output Length Predictions"
(arXiv:2604.00499, 2026) model a prompt's response length as X = exp(mu + sigma * Y) with
Y ~ Student t(nu), fit (mu, sigma) to repeated generations of each training prompt by maximum
likelihood with nu fixed at 3.5 (L-BFGS-B), and train a predictor to regress the z-scored
targets mu and log(1 + sigma) with a mean squared error. This module holds the per-prompt
fit and the scores of the predicted distribution; lenrank.train --loss tie is the predictor.

A log-t variable has no finite mean, so, as in the paper, lengths are censored at the
generation cap: the predicted mean is E[min(X, cap)], and CRPS, quantiles and coverage use the
[1, cap] range and the censoring convention of lenrank.dist and lenrank.gaussian.
"""
from __future__ import annotations

import numpy as np
import torch
from scipy.integrate import trapezoid
from scipy.optimize import minimize
from scipy.special import stdtr, stdtrit

from lenrank.dist import censored_flags

NU = 3.5
SIGMA_MIN = 1e-3  # lower bound of the fitted and predicted scale (log-length units)


def fit_one(log_lengths, nu: float = NU) -> tuple[float, float]:
    """Maximum-likelihood (mu, sigma) of a location-scale t(nu) for one prompt's log lengths.

    With fewer than two distinct values the scale is not identified; the fit is then the mean
    log length and SIGMA_MIN.
    """
    x = np.asarray(log_lengths, dtype=np.float64).reshape(-1)
    if x.size == 0 or not np.isfinite(x).all():
        raise ValueError("log lengths must be finite and non-empty")
    if np.ptp(x) == 0:
        return float(x[0]), SIGMA_MIN

    def nll(p: np.ndarray) -> float:
        z = (x - p[0]) / p[1]
        return float(x.size * np.log(p[1]) + 0.5 * (nu + 1) * np.log1p(z * z / nu).sum())

    start = np.array([np.median(x), max(float(x.std()), 10 * SIGMA_MIN)])
    res = minimize(nll, start, method="L-BFGS-B", bounds=[(None, None), (SIGMA_MIN, None)])
    return float(res.x[0]), float(max(res.x[1], SIGMA_MIN))


def fit_groups(lengths, codes, nu: float = NU) -> tuple[np.ndarray, np.ndarray]:
    """Per-prompt fits: (mu, sigma), each indexed by prompt code 0..G-1.

    lengths: response lengths in tokens (values below 1 count as 1; capped responses count at
    their recorded length, as in the paper, which fits the generated lengths as they are).
    codes: integer prompt id of every row.
    """
    y = np.log(np.maximum(np.asarray(lengths, dtype=np.float64).reshape(-1), 1.0))
    codes = np.asarray(codes).reshape(-1)
    if codes.shape != y.shape:
        raise ValueError("lengths and prompt codes differ in length")
    order = np.argsort(codes, kind="stable")
    bounds = np.flatnonzero(np.diff(codes[order])) + 1
    n_groups = int(codes.max()) + 1 if codes.size else 0
    mu, sigma = np.full(n_groups, np.nan), np.full(n_groups, np.nan)
    for rows in np.split(order, bounds):
        mu[codes[rows[0]]], sigma[codes[rows[0]]] = fit_one(y[rows], nu)
    if np.isnan(mu).any():
        raise ValueError("prompt codes must cover 0..G-1")
    return mu, sigma


def parameters(out: torch.Tensor, stats: dict) -> torch.Tensor:
    """Map the two z-scored head outputs to (mu, sigma) in log-length units."""
    out = out.float()
    mu = out[:, 0] * stats["mu_std"] + stats["mu_mean"]
    sigma = torch.expm1(out[:, 1] * stats["s_std"] + stats["s_mean"]).clamp_min(SIGMA_MIN)
    return torch.stack((mu, sigma), dim=-1)


def _validate(mu, sigma) -> tuple[np.ndarray, np.ndarray]:
    mu = np.asarray(mu, dtype=np.float64).reshape(-1)
    sigma = np.asarray(sigma, dtype=np.float64).reshape(-1)
    if mu.shape != sigma.shape or not np.isfinite(mu).all() or not np.isfinite(sigma).all() or np.any(sigma <= 0):
        raise ValueError("log-t locations and positive scales must be finite and aligned")
    return mu, sigma


def cdf(mu, sigma, x, nu: float = NU) -> np.ndarray:
    """P(X <= x) for x > 0; mu and sigma broadcast against x."""
    return stdtr(nu, (np.log(x) - mu) / sigma)


def quantiles(mu, sigma, levels, nu: float = NU) -> np.ndarray:
    """Quantiles [N, len(levels)] in tokens (not clipped to the cap)."""
    mu, sigma = _validate(mu, sigma)
    levels = np.atleast_1d(np.asarray(levels, dtype=np.float64))
    if np.any((levels <= 0) | (levels >= 1)):
        raise ValueError("quantile levels must be between zero and one")
    with np.errstate(over="ignore"):
        return np.exp(mu[:, None] + sigma[:, None] * stdtrit(nu, levels)[None, :])


def censored_mean(mu, sigma, cap: float, nu: float = NU, grid_size: int = 1024) -> np.ndarray:
    """E[min(max(X, 1), cap)] = 1 + integral_1^cap (1 - F(x)) dx."""
    mu, sigma = _validate(mu, sigma)
    grid = np.geomspace(1.0, float(cap), grid_size)
    out = np.empty(mu.size)
    for start in range(0, mu.size, 2048):
        s = slice(start, start + 2048)
        out[s] = 1.0 + trapezoid(1.0 - cdf(mu[s, None], sigma[s, None], grid[None, :], nu), grid, axis=1)
    return out


def crps(mu, sigma, y, cap: float, censored=None, nu: float = NU, grid_size: int = 2048) -> np.ndarray:
    """Per-row CRPS on [1, cap] in tokens, with the censoring convention of lenrank.dist.crps."""
    mu, sigma = _validate(mu, sigma)
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    if y.shape != mu.shape:
        raise ValueError("lengths and predictions differ in length")
    cens = censored_flags(y, cap, censored)
    y = np.where(cens, cap, np.clip(y, 1, cap))
    grid = np.geomspace(1, cap, grid_size)
    result = np.empty(len(y))
    for start in range(0, len(y), 512):
        s = slice(start, start + 512)
        F = cdf(mu[s, None], sigma[s, None], grid[None, :], nu)
        target = ((grid[None, :] >= y[s, None]) & ~cens[s, None]).astype(float)
        squared = (F - target) ** 2
        total = trapezoid(squared, grid, axis=1)
        # Split the grid cell at the observation so the jump of the indicator is exact.
        index = np.clip(np.searchsorted(grid, y[s], side="right") - 1, 0, len(grid) - 2)
        r = np.arange(len(index))
        fy = cdf(mu[s], sigma[s], y[s], nu)
        zl, zr = grid[index], grid[index + 1]
        split = 0.5 * (y[s] - zl) * (squared[r, index] + fy**2)
        split += 0.5 * (zr - y[s]) * ((fy - 1) ** 2 + squared[r, index + 1])
        naive = 0.5 * (zr - zl) * (squared[r, index] + squared[r, index + 1])
        result[s] = total + np.where(cens[s], 0, split - naive)
    return result


def coverage(mu, sigma, y, cap: float, censored, levels, nu: float = NU) -> np.ndarray:
    """Share of answers inside each central interval; a capped answer counts iff the upper end reaches the cap."""
    mu, sigma = _validate(mu, sigma)
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    cens = censored_flags(y, cap, censored)
    levels = np.asarray(levels, dtype=np.float64)
    lo = quantiles(mu, sigma, (1 - levels) / 2, nu)
    hi = quantiles(mu, sigma, (1 + levels) / 2, nu)
    return np.where(cens[:, None], hi >= cap, (lo <= y[:, None]) & (y[:, None] <= hi)).mean(axis=0)
