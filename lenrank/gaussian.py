"""Gaussian length predictions in token units."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from scipy.special import ndtr, ndtri
from scipy.integrate import trapezoid

from lenrank.dist import censored_flags


def parameters(out: torch.Tensor, scale: float, sigma_floor: float) -> torch.Tensor:
    """Map two raw outputs to mean and standard deviation in tokens."""
    if scale <= 0 or sigma_floor <= 0:
        raise ValueError("scale and sigma_floor must be positive")
    out = out.float()
    return torch.stack((out[:, 0] * scale, (F.softplus(out[:, 1]) + sigma_floor) * scale), dim=-1)


def nll_torch(out: torch.Tensor, lengths: torch.Tensor, scale: float, sigma_floor: float) -> torch.Tensor:
    """Uncensored Gaussian NLL in token units, without the normalizing constant."""
    pred = parameters(out, scale, sigma_floor)
    y = lengths.to(device=pred.device, dtype=torch.float32).reshape(-1)
    mean, sigma = pred.unbind(dim=-1)
    return (torch.log(sigma) + 0.5 * ((y - mean) / sigma).square()).mean()


def _validate(mean, sigma):
    mean = np.asarray(mean, dtype=np.float64).reshape(-1)
    sigma = np.asarray(sigma, dtype=np.float64).reshape(-1)
    if mean.shape != sigma.shape or not np.isfinite(mean).all() or not np.isfinite(sigma).all() or np.any(sigma <= 0):
        raise ValueError("Gaussian means and positive standard deviations must be finite and aligned")
    return mean, sigma


def nll(mean, sigma, y):
    mean, sigma = _validate(mean, sigma)
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    if y.shape != mean.shape or not np.isfinite(y).all():
        raise ValueError("lengths must be finite and aligned with predictions")
    return float(np.mean(np.log(sigma) + 0.5 * ((y - mean) / sigma) ** 2))


def quantiles(mean, sigma, levels):
    mean, sigma = _validate(mean, sigma)
    levels = np.atleast_1d(np.asarray(levels, dtype=np.float64))
    if np.any((levels <= 0) | (levels >= 1)):
        raise ValueError("quantile levels must be between zero and one")
    return mean[:, None] + sigma[:, None] * ndtri(levels)[None, :]


def capped_mean(mean, sigma, cap):
    """Expectation of the Gaussian clipped to [1, cap]."""
    mean, sigma = _validate(mean, sigma)
    a, b = (1 - mean) / sigma, (cap - mean) / sigma
    phi_a = np.exp(-0.5 * a * a) / np.sqrt(2 * np.pi)
    phi_b = np.exp(-0.5 * b * b) / np.sqrt(2 * np.pi)
    return ndtr(a) + mean * (ndtr(b) - ndtr(a)) + sigma * (phi_a - phi_b) + cap * ndtr(-b)


def crps(mean, sigma, y, cap, censored=None, grid_size=2048):
    """Per-row CRPS integrated over [1, cap], with the existing censoring convention."""
    mean, sigma = _validate(mean, sigma)
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    if y.shape != mean.shape:
        raise ValueError("lengths and predictions differ in length")
    cens = censored_flags(y, cap, censored)
    y = np.where(cens, cap, np.clip(y, 1, cap))
    grid = np.geomspace(1, cap, grid_size)
    result = np.empty(len(y))
    for start in range(0, len(y), 512):
        s = slice(start, start + 512)
        cdf = ndtr((grid[None, :] - mean[s, None]) / sigma[s, None])
        target = ((grid[None, :] >= y[s, None]) & ~cens[s, None]).astype(float)
        squared = (cdf - target) ** 2
        total = trapezoid(squared, grid, axis=1)
        # Split the grid cell at the observation to avoid approximating the target jump.
        index = np.clip(np.searchsorted(grid, y[s], side="right") - 1, 0, len(grid) - 2)
        r = np.arange(len(index))
        fy = ndtr((y[s] - mean[s]) / sigma[s])
        zl, zr = grid[index], grid[index + 1]
        split = 0.5 * (y[s] - zl) * (squared[r, index] + fy**2)
        split += 0.5 * (zr - y[s]) * ((fy - 1)**2 + squared[r, index + 1])
        naive = 0.5 * (zr - zl) * (squared[r, index] + squared[r, index + 1])
        result[s] = total + np.where(cens[s], 0, split - naive)
    return result


def coverage(mean, sigma, y, cap, censored, levels):
    mean, sigma = _validate(mean, sigma)
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    cens = censored_flags(y, cap, censored)
    levels = np.asarray(levels, dtype=np.float64)
    lo = quantiles(mean, sigma, (1 - levels) / 2)
    hi = quantiles(mean, sigma, (1 + levels) / 2)
    return np.where(cens[:, None], hi >= cap, (lo <= y[:, None]) & (y[:, None] <= hi)).mean(axis=0)
