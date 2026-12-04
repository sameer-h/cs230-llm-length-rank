"""Gaussian length predictions in token units."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from scipy.special import log_ndtr, ndtr, ndtri

from lenrank.dist import censored_flags, _crps_cdf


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


def observations(lengths, cap, censored=None):
    """Validate labels and retain the actual threshold of below-cap censoring."""
    y = np.asarray(lengths, dtype=np.float64).reshape(-1)
    if not np.isfinite(cap) or cap <= 1 or not np.isfinite(y).all() or np.any(y < 0):
        raise ValueError("cap must exceed one and lengths must be finite and non-negative")
    if censored is not None:
        c = np.asarray(censored).reshape(-1)
        if c.shape != y.shape or not np.isin(c, [0, 1]).all():
            raise ValueError("censored flags must be aligned booleans or zero/one values")
    return np.clip(y, 1, cap), censored_flags(y, cap, censored)


def _log_ndtr_torch(x):
    # Older torch float32 log_ndtr backward can overflow or vanish in the far left tail.
    result = torch.empty_like(x)
    central = x >= -10
    result[central] = torch.special.log_ndtr(x[central])
    t = -x[~central]
    r = t.reciprocal().square()
    correction = -r + 3 * r**2 - 15 * r**3 + 105 * r**4 - 945 * r**5
    result[~central] = -0.5 * t.square() - t.log() - 0.5 * np.log(2 * np.pi) + torch.log1p(correction)
    return result


def censored_normal_nll_torch(mean, sigma, lengths, cap, censored=None, log_space=False):
    """Full density/survival NLL; log_space includes the token-density Jacobian."""
    if not np.isfinite(cap) or cap <= 1:
        raise ValueError("cap must be finite and exceed one")
    y = lengths.to(device=mean.device, dtype=torch.float32).reshape(-1)
    if y.shape != mean.shape or not torch.isfinite(y).all() or (y < 0).any():
        raise ValueError("lengths must be finite, non-negative and aligned")
    c = y >= cap
    if censored is not None:
        flags = torch.as_tensor(censored, device=mean.device).reshape(-1)
        if flags.shape != y.shape or not ((flags == 0) | (flags == 1)).all():
            raise ValueError("censored flags must be aligned booleans or zero/one values")
        c = c | flags.bool()
    t = y.clamp(1, cap)
    x = t.log() if log_space else t
    values = torch.empty_like(y)
    z = (x[~c] - mean[~c]) / sigma[~c]
    values[~c] = sigma[~c].log() + 0.5 * np.log(2 * np.pi) + 0.5 * z.square()
    if log_space:
        values[~c] = values[~c] + x[~c]
    values[c] = -_log_ndtr_torch((mean[c] - x[c]) / sigma[c])
    return values.mean()


def censored_nll_torch(out, lengths, scale, sigma_floor, cap, censored=None):
    mean, sigma = parameters(out, scale, sigma_floor).unbind(dim=-1)
    return censored_normal_nll_torch(mean, sigma, lengths, cap, censored)


def censored_nll(mean, sigma, y, cap, censored=None):
    mean, sigma = _validate(mean, sigma)
    t, c = observations(y, cap, censored)
    if t.shape != mean.shape:
        raise ValueError("lengths and predictions must be aligned")
    values = np.empty_like(t)
    values[~c] = np.log(sigma[~c]) + 0.5 * np.log(2 * np.pi) + 0.5 * ((t[~c] - mean[~c]) / sigma[~c]) ** 2
    values[c] = -log_ndtr((mean[c] - t[c]) / sigma[c])
    return float(values.mean())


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
    if len(y) != len(mean):
        raise ValueError("lengths and predictions differ in length")
    return _crps_cdf(y, cap, censored,
                     lambda s, z: ndtr((z[None, :] - mean[s, None]) / sigma[s, None]),
                     lambda s, z: ndtr((z - mean[s]) / sigma[s]), grid_size)


def coverage(mean, sigma, y, cap, censored, levels):
    mean, sigma = _validate(mean, sigma)
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    cens = censored_flags(y, cap, censored)
    levels = np.asarray(levels, dtype=np.float64)
    lo = quantiles(mean, sigma, (1 - levels) / 2)
    hi = quantiles(mean, sigma, (1 + levels) / 2)
    return np.where(cens[:, None], hi >= cap, (lo <= y[:, None]) & (y[:, None] <= hi)).mean(axis=0)
