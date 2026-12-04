"""Binned response-length distributions."""
from __future__ import annotations

from typing import Sequence

import numpy as np
from scipy.integrate import trapezoid

__all__ = [
    "make_log_bins",
    "bin_index",
    "censored_flags",
    "bin_representatives",
    "probs_to_cdf_on_grid",
    "quantiles",
    "mean_length",
    "crps",
    "coverage",
    "censored_nll",
    "censored_nll_torch",
    "DEFAULT_QUANTILES",
]

DEFAULT_QUANTILES = {"pred_median": 0.5, "pred_q05": 0.05, "pred_q10": 0.10, "pred_q90": 0.90, "pred_q95": 0.95}
_CHUNK_ROWS = 4096
_TINY = 1e-300


def make_log_bins(cap: float = 2048, n_bins: int = 64) -> np.ndarray:
    """Log-spaced bin edges from 1 to the cap."""
    if n_bins < 2:
        raise ValueError("n_bins must be >= 2 (at least one finite bin plus the overflow bin)")
    if cap <= 1:
        raise ValueError("cap must exceed 1")
    edges = np.geomspace(1.0, float(cap), int(n_bins))
    edges[0], edges[-1] = 1.0, float(cap)
    return edges


def _check_edges(edges) -> np.ndarray:
    e = np.asarray(edges, dtype=np.float64).reshape(-1)
    if e.size < 2 or not np.all(np.diff(e) > 0) or e[0] <= 0:
        raise ValueError("edges must be a strictly increasing positive array with >= 2 entries")
    return e


def bin_index(lengths, edges) -> np.ndarray:
    """Bin number of each length."""
    e = _check_edges(edges)
    y = np.asarray(lengths, dtype=np.float64).reshape(-1)
    return np.clip(np.searchsorted(e, y, side="right") - 1, 0, e.size - 1).astype(np.int64)


def censored_flags(lengths, cap: float, censored=None) -> np.ndarray:
    """True for responses that hit the token cap."""
    y = np.asarray(lengths, dtype=np.float64).reshape(-1)
    flags = y >= float(cap)
    if censored is not None:
        c = np.asarray(censored).reshape(-1)
        if c.shape != y.shape:
            raise ValueError("censored flags and lengths differ in length")
        flags = flags | (np.nan_to_num(c.astype(np.float64), nan=0.0) != 0)
    return flags


def bin_representatives(edges, overflow_value: float | None = None) -> np.ndarray:
    """Geometric midpoint of each finite bin; the overflow bin is represented by the cap."""
    e = _check_edges(edges)
    reps = np.sqrt(e[:-1] * e[1:])
    return np.append(reps, float(e[-1] if overflow_value is None else overflow_value))


def _as_probs(probs, n_bins: int) -> np.ndarray:
    """Bin probabilities as float64, rows summing to 1."""
    P = np.asarray(probs, dtype=np.float64)
    if P.ndim == 1:
        P = P[None, :]
    if P.ndim != 2 or P.shape[1] != n_bins:
        raise ValueError(f"probs must have shape [N, {n_bins}] (one column per bin), got {P.shape}")
    P = np.clip(P, 0.0, None)
    return P / np.maximum(P.sum(axis=1, keepdims=True), _TINY)


def _mass_below_edges(P: np.ndarray) -> np.ndarray:
    """Probability mass below each bin edge."""
    return np.concatenate([np.zeros((P.shape[0], 1)), np.cumsum(P[:, :-1], axis=1)], axis=1)


def _finite_position(e: np.ndarray, z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Bin and position inside the bin for each point."""
    loge = np.log(e)
    k = np.clip(np.searchsorted(e, z, side="right") - 1, 0, e.size - 2)
    frac = (np.log(np.maximum(z, e[0])) - loge[k]) / (loge[k + 1] - loge[k])
    return k, np.clip(frac, 0.0, 1.0)


def probs_to_cdf_on_grid(probs, edges, grid) -> np.ndarray:
    """CDF of every row on a grid of lengths."""
    e = _check_edges(edges)
    P = _as_probs(probs, e.size)
    z = np.asarray(grid, dtype=np.float64).reshape(-1)
    k, frac = _finite_position(e, z)
    F = _mass_below_edges(P)[:, k] + P[:, k] * frac[None, :]
    F[:, z < e[0]] = 0.0
    return F


def _cdf_at_rows(P: np.ndarray, e: np.ndarray, z: np.ndarray) -> np.ndarray:
    """CDF of each row at its own point."""
    k, frac = _finite_position(e, z)
    r = np.arange(P.shape[0])
    F = _mass_below_edges(P)[r, k] + P[r, k] * frac
    return np.where(z < e[0], 0.0, F)


def quantiles(probs, edges, qs: float | Sequence[float]) -> np.ndarray:
    """Quantiles by log-linear interpolation inside the bin where the CDF crosses q."""
    e = _check_edges(edges)
    P = _as_probs(probs, e.size)
    scalar = np.ndim(qs) == 0
    q = np.atleast_1d(np.asarray(qs, dtype=np.float64))
    if np.any((q < 0) | (q > 1)):
        raise ValueError("quantile levels must lie in [0, 1]")
    loge = np.log(e)
    cum = np.cumsum(P, axis=1)
    below = cum - P
    r = np.arange(P.shape[0])
    out = np.empty((P.shape[0], q.size))
    for j, qj in enumerate(q):
        b = np.minimum((cum < qj).sum(axis=1), e.size - 1)
        frac = np.clip((qj - below[r, b]) / np.maximum(P[r, b], _TINY), 0.0, 1.0)
        bf = np.minimum(b, e.size - 2)
        z = np.exp(loge[bf] + frac * (loge[bf + 1] - loge[bf]))
        out[:, j] = np.where(b == e.size - 1, e[-1], z)
    return out[:, 0] if scalar else out


def mean_length(probs, edges, overflow_value: float | None = None) -> np.ndarray:
    """Predicted mean length in tokens."""
    e = _check_edges(edges)
    return _as_probs(probs, e.size) @ bin_representatives(e, overflow_value)


def _crps_grid(e: np.ndarray, cap: float, grid_size: int) -> np.ndarray:
    """Log-spaced grid on [1, cap] that includes the bin edges."""
    g = np.geomspace(1.0, cap, max(int(grid_size), 2))
    return np.unique(np.concatenate([g, e[(e >= 1.0) & (e <= cap)]]))


def _crps_cdf(y, cap, censored, cdf_grid, cdf_rows, grid_size=2048, extra_edges=()):
    """Bounded CRPS of a continuous CDF; callbacks accept a row slice and evaluation points."""
    if not np.isfinite(cap) or cap <= 1 or grid_size < 2:
        raise ValueError("CRPS cap must exceed one and grid_size must be at least two")
    y = np.asarray(y, np.float64).reshape(-1)
    cens = censored_flags(y, cap, censored)
    y = np.where(cens, cap, np.clip(y, 1, cap))
    grid = _crps_grid(np.asarray(extra_edges, np.float64), cap, grid_size)
    result = np.empty(len(y))
    for start in range(0, len(y), 512):
        s = slice(start, start + 512)
        cdf = cdf_grid(s, grid)
        target = ((grid[None, :] >= y[s, None]) & ~cens[s, None]).astype(float)
        squared = (cdf - target) ** 2
        total = trapezoid(squared, grid, axis=1)
        # Split the observation cell so its indicator jump is integrated exactly.
        index = np.clip(np.searchsorted(grid, y[s], side="right") - 1, 0, len(grid) - 2)
        r = np.arange(len(index))
        fy = cdf_rows(s, y[s])
        zl, zr = grid[index], grid[index + 1]
        split = 0.5 * (y[s] - zl) * (squared[r, index] + fy**2)
        split += 0.5 * (zr - y[s]) * ((fy - 1)**2 + squared[r, index + 1])
        naive = 0.5 * (zr - zl) * (squared[r, index] + squared[r, index + 1])
        result[s] = total + np.where(cens[s], 0, split - naive)
    return result


def crps(
    probs_or_point,
    y,
    edges=None,
    cap: float = 2048,
    censored=None,
    grid_size: int = 512,
    reduction: str = "mean",
    chunk_rows: int = _CHUNK_ROWS,
):
    """Continuous ranked probability score on [1, cap], in token units."""
    cap = float(cap)
    yv = np.asarray(y, dtype=np.float64).reshape(-1)
    cens = censored_flags(yv, cap, censored)
    y_eff = np.where(cens, cap, np.clip(yv, 1.0, cap))
    pred = np.asarray(probs_or_point, dtype=np.float64)

    if pred.ndim == 1:
        if pred.shape[0] != yv.shape[0]:
            raise ValueError("point predictions and y differ in length")
        scores = np.abs(np.clip(pred, 1.0, cap) - y_eff)
    else:
        e = _check_edges(edges)
        if not np.isclose(e[-1], cap):
            raise ValueError(f"edges end at {e[-1]} but cap is {cap}; the overflow bin must start at the cap")
        if pred.shape[0] != yv.shape[0]:
            raise ValueError("probabilities and y differ in length")
        z = _crps_grid(e, cap, grid_size)
        dz = np.diff(z)
        G = z.size
        scores = np.empty(yv.shape[0])
        for s in range(0, yv.shape[0], chunk_rows):
            P = _as_probs(pred[s : s + chunk_rows], e.size)
            ye, ce = y_eff[s : s + chunk_rows], cens[s : s + chunk_rows]
            F = probs_to_cdf_on_grid(P, e, z)
            ind = (z[None, :] >= ye[:, None]) & ~ce[:, None]
            f = (F - ind) ** 2
            total = (0.5 * (f[:, :-1] + f[:, 1:]) * dz[None, :]).sum(axis=1)
            i = np.clip(np.searchsorted(z, ye, side="right") - 1, 0, G - 2)
            r = np.arange(P.shape[0])
            Fy = _cdf_at_rows(P, e, ye)
            zl, zr, fl, fr = z[i], z[i + 1], f[r, i], f[r, i + 1]
            split = 0.5 * (ye - zl) * (fl + Fy**2) + 0.5 * (zr - ye) * ((Fy - 1.0) ** 2 + fr)
            naive = 0.5 * (zr - zl) * (fl + fr)
            scores[s : s + chunk_rows] = total + np.where(ce, 0.0, split - naive)
    if reduction == "none":
        return scores
    if reduction == "mean":
        return float(scores.mean()) if scores.size else float("nan")
    raise ValueError("reduction must be 'mean' or 'none'")


def coverage(probs, y, edges, cap: float = 2048, censored=None, level: float | Sequence[float] = 0.9):
    """Share of observations inside the central prediction interval."""
    e = _check_edges(edges)
    yv = np.asarray(y, dtype=np.float64).reshape(-1)
    cens = censored_flags(yv, cap, censored)
    lv = np.atleast_1d(np.asarray(level, dtype=np.float64))
    if np.any((lv <= 0) | (lv >= 1)):
        raise ValueError("coverage levels must lie in (0, 1)")
    qs = np.concatenate([0.5 - lv / 2, 0.5 + lv / 2])
    inside = np.zeros(lv.size)
    pred = np.asarray(probs)
    for s in range(0, yv.shape[0], _CHUNK_ROWS):
        Q = quantiles(pred[s : s + _CHUNK_ROWS], e, qs)
        lo, hi = Q[:, : lv.size], Q[:, lv.size :]
        yc, cc = yv[s : s + _CHUNK_ROWS, None], cens[s : s + _CHUNK_ROWS, None]
        ok = np.where(cc, hi >= float(cap), (lo <= yc) & (yc <= hi))
        inside += ok.sum(axis=0)
    cov = inside / max(yv.shape[0], 1)
    return float(cov[0]) if np.ndim(level) == 0 else cov


def _censored_log_weights(y, cens, e: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Target bin and log weight for the censored likelihood."""
    cap = e[-1]
    c = np.where(cens, np.minimum(y, cap), y)
    b = bin_index(c, e)
    k, frac = _finite_position(e, c)
    frac = np.where(b == e.size - 1, 0.0, frac)
    log_keep = np.where(cens, np.log1p(-np.minimum(frac, 1.0 - 1e-12)), 0.0)
    return b, log_keep


def censored_nll(probs, y, edges, censored=None, reduction: str = "mean"):
    """Negative log-likelihood (nats) of the observed bins with right-censoring."""
    e = _check_edges(edges)
    yv = np.asarray(y, dtype=np.float64).reshape(-1)
    cens = censored_flags(yv, e[-1], censored)
    b, log_keep = _censored_log_weights(yv, cens, e)
    out = np.empty(yv.shape[0])
    pred = np.asarray(probs)
    for s in range(0, yv.shape[0], _CHUNK_ROWS):
        P = _as_probs(pred[s : s + _CHUNK_ROWS], e.size)
        bs, cs = b[s : s + _CHUNK_ROWS], cens[s : s + _CHUNK_ROWS]
        r = np.arange(P.shape[0])
        above = P[:, ::-1].cumsum(axis=1)[:, ::-1]
        surv_tail = np.where(bs + 1 < e.size, above[r, np.minimum(bs + 1, e.size - 1)], 0.0)
        lik = np.where(cs, np.exp(log_keep[s : s + _CHUNK_ROWS]) * P[r, bs] + surv_tail, P[r, bs])
        out[s : s + _CHUNK_ROWS] = -np.log(np.maximum(lik, 1e-30))
    if reduction == "none":
        return out
    return float(out.mean()) if out.size else float("nan")


def censored_nll_torch(logits, lengths, censored=None, edges=None):
    """Censored NLL of a binned length head, averaged over the batch (training loss)."""
    import torch
    import torch.nn.functional as F

    e = _check_edges(make_log_bins() if edges is None else edges)
    if logits.ndim != 2 or logits.shape[1] != e.size:
        raise ValueError(f"logits must have shape [N, {e.size}], got {tuple(logits.shape)}")
    logp = F.log_softmax(logits.to(torch.float32), dim=-1)
    y = torch.as_tensor(lengths).detach().to("cpu", torch.float64).numpy().reshape(-1)
    c_in = None if censored is None else torch.as_tensor(censored).detach().cpu().numpy()
    cens = censored_flags(y, e[-1], c_in)
    b, log_keep = _censored_log_weights(y, cens, e)
    k = np.arange(e.size)[None, :]
    w = np.where(k == b[:, None], log_keep[:, None], np.where((k > b[:, None]) & cens[:, None], 0.0, -np.inf))
    w = torch.from_numpy(w.astype(np.float32)).to(logp.device)
    return -torch.logsumexp(logp + w, dim=1).mean()
