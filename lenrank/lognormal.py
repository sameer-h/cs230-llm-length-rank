"""Log-normal forecasts, with opt-in right-censored likelihood and capped summaries."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from scipy.special import log_ndtr, ndtr, ndtri

from lenrank import gaussian as G
from lenrank import dist as D

POLICY = "exact_observations_full_support"
CAP_POLICY = "cap_aware"
EVALUATION_POLICIES = (POLICY, CAP_POLICY)
NLL_CONVENTION = "uncensored log-normal token density; Jacobian included; no 0.5*log(2*pi)"
SIGMA_FLOOR = 1e-3
BASIS_REVISION = "894bcfa01cd16022961d6e94102698033d349e13"


def parameters(out: torch.Tensor, sigma_floor: float = SIGMA_FLOOR) -> torch.Tensor:
    if not np.isfinite(sigma_floor) or sigma_floor <= 0:
        raise ValueError("lognormal sigma_floor must be finite and positive")
    if out.ndim != 2 or out.shape[1] != 2 or not torch.isfinite(out).all():
        raise ValueError("lognormal outputs must be finite [N, 2] values")
    out = out.float()
    return torch.stack((out[:, 0], F.softplus(out[:, 1]) + sigma_floor), dim=-1)


def nll_torch(out: torch.Tensor, lengths: torch.Tensor, sigma_floor: float = SIGMA_FLOOR) -> torch.Tensor:
    mu, sigma = parameters(out, sigma_floor).unbind(dim=-1)
    y = lengths.to(device=mu.device, dtype=torch.float32).reshape(-1)
    if y.shape != mu.shape or not torch.isfinite(y).all() or torch.any(y <= 0):
        raise ValueError("lognormal lengths must be finite, positive and aligned")
    log_y = y.log()
    return (log_y + sigma.log() + 0.5 * ((log_y - mu) / sigma).square()).mean()


def _validate(mu, sigma):
    mu, sigma = np.asarray(mu, np.float64).reshape(-1), np.asarray(sigma, np.float64).reshape(-1)
    if mu.shape != sigma.shape or not np.isfinite(mu).all() or not np.isfinite(sigma).all() or np.any(sigma <= 0):
        raise ValueError("lognormal locations and positive scales must be finite and aligned")
    return mu, sigma


def _lengths(y, mu):
    y = np.asarray(y, np.float64).reshape(-1)
    if y.shape != mu.shape or not np.isfinite(y).all() or np.any(y <= 0):
        raise ValueError("lognormal lengths must be finite, positive and aligned")
    return y


def _finite(value):
    if not np.isfinite(value).all():
        raise FloatingPointError("nonfinite lognormal prediction or metric")
    return value


def nll(mu, sigma, y):
    mu, sigma = _validate(mu, sigma)
    log_y = np.log(_lengths(y, mu))
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        return float(_finite(np.mean(log_y + np.log(sigma) + 0.5 * ((log_y - mu) / sigma) ** 2)))


def mean(mu, sigma):
    mu, sigma = _validate(mu, sigma)
    with np.errstate(over="raise", invalid="raise", under="raise"):
        return _finite(np.exp(mu + 0.5 * sigma**2))


def censored_nll_torch(out, lengths, cap, censored=None, sigma_floor=1e-3):
    mu, sigma = parameters(out, sigma_floor).unbind(dim=-1)
    return G.censored_normal_nll_torch(mu, sigma, lengths, cap, censored, log_space=True)


def censored_nll(mu, sigma, y, cap, censored=None):
    mu, sigma = _validate(mu, sigma)
    t, c = G.observations(y, cap, censored)
    if t.shape != mu.shape:
        raise ValueError("lengths and predictions must be aligned")
    x = np.log(t)
    values = np.empty_like(t)
    values[~c] = x[~c] + np.log(sigma[~c]) + 0.5 * np.log(2 * np.pi) + 0.5 * ((x[~c] - mu[~c]) / sigma[~c]) ** 2
    values[c] = -log_ndtr((mu[c] - x[c]) / sigma[c])
    return float(values.mean())


def capped_mean(mu, sigma, cap):
    """E[min(max(X, 1), cap)], evaluated without exp(mu + sigma**2/2)."""
    mu, sigma = _validate(mu, sigma)
    if not np.isfinite(cap) or cap <= 1:
        raise ValueError("cap must be finite and exceed one")
    a, b = -mu / sigma, (np.log(cap) - mu) / sigma
    lo, hi = a - sigma, b - sigma
    right = lo > 0
    large = np.where(right, log_ndtr(-lo), log_ndtr(hi))
    small = np.where(right, log_ndtr(-hi), log_ndtr(lo))
    with np.errstate(divide="ignore"):
        log_mass = large + np.log(-np.expm1(small - large))
    interior = np.exp(np.minimum(mu + 0.5 * sigma**2 + log_mass, np.log(cap)))
    result = ndtr(a) + interior + cap * ndtr(-b)
    return np.clip(result, 1, cap)


def quantiles(mu, sigma, levels, cap=None):
    mu, sigma = _validate(mu, sigma)
    levels = np.atleast_1d(np.asarray(levels, np.float64))
    if levels.ndim != 1 or not np.isfinite(levels).all() or np.any((levels <= 0) | (levels >= 1)):
        raise ValueError("quantile levels must be finite and between zero and one")
    log_q = mu[:, None] + sigma[:, None] * ndtri(levels)
    if cap is None:
        with np.errstate(over="raise", invalid="raise", under="raise"):
            return _finite(np.exp(log_q))
    if not np.isfinite(cap) or cap <= 1:
        raise ValueError("quantile cap must be finite and exceed one")
    return np.where(log_q >= np.log(cap), float(cap), np.exp(np.clip(log_q, 0, np.log(cap))))


def crps(mu, sigma, y, cap=None, censored=None, grid_size=2048):
    """Full-support analytic CRPS, or capped CRPS using the baseline's integration grid."""
    mu, sigma = _validate(mu, sigma)
    y = _lengths(y, mu)
    if cap is not None:
        result = D._crps_cdf(y, cap, censored,
                             lambda s, z: ndtr((np.log(z)[None, :] - mu[s, None]) / sigma[s, None]),
                             lambda s, z: ndtr((np.log(z) - mu[s]) / sigma[s]),
                             grid_size, extra_edges=D.make_log_bins(cap, 64))
        _finite(result)
        if np.any(result < 0):
            raise FloatingPointError("negative cap-aware lognormal CRPS")
        return result
    z = (np.log(y) - mu) / sigma
    result = y * (2 * ndtr(z) - 1) + 2 * mean(mu, sigma) * (ndtr(-sigma / np.sqrt(2)) - ndtr(z - sigma))
    _finite(result)
    if np.any(result < 0):
        raise FloatingPointError("negative lognormal CRPS")
    return result


def coverage(mu, sigma, y, levels, cap=None, censored=None):
    mu, sigma = _validate(mu, sigma)
    y = _lengths(y, mu)
    levels = np.atleast_1d(np.asarray(levels, np.float64))
    lo = quantiles(mu, sigma, (1 - levels) / 2, cap)
    hi = quantiles(mu, sigma, (1 + levels) / 2, cap)
    if cap is not None:
        c = D.censored_flags(y, cap, censored)
        return np.where(c[:, None], hi >= cap, (lo <= y[:, None]) & (y[:, None] <= hi)).mean(axis=0)
    return ((lo <= y[:, None]) & (y[:, None] <= hi)).mean(axis=0)


def prediction_columns(mu, sigma, cap=None):
    q = quantiles(mu, sigma, list(D.DEFAULT_QUANTILES.values()), cap)
    return {"pred_lognormal_mu": np.asarray(mu), "pred_lognormal_sigma": np.asarray(sigma),
            "pred_mean": mean(mu, sigma) if cap is None else capped_mean(mu, sigma, cap),
            **{name: q[:, i] for i, name in enumerate(D.DEFAULT_QUANTILES)}}
