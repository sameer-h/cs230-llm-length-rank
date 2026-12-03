"""Binned response-length distributions: bins, CDF, quantiles, censored NLL, CRPS, coverage.

The distribution head outputs probabilities p(b | x) over `n_bins` length bins: n_bins - 1
finite bins log-spaced over [1, cap) plus one overflow bin [cap, inf) that absorbs responses
that hit the generation cap (right-censored). Inside a finite bin the length is modeled as
uniform in log space, so the CDF is piecewise linear in log(z) and every quantity below
(CDF, quantiles, CRPS) has a simple vectorized form. The overflow bin has no shape: the
CDF is resolved only on [1, cap], and its mass sits above the cap.

Conventions
-----------
- `edges` has n_bins entries, edges[0] = 1 and edges[-1] = cap. Finite bin k (0 <= k <= n_bins - 2)
  is [edges[k], edges[k+1]); bin n_bins - 1 is [cap, inf). So `probs.shape[1] == len(edges)`.
- A row is censored when its flag says so or when its length is >= cap (the head cannot
  resolve lengths above the cap, so such rows are censored by construction).
- All NumPy functions work in float64, renormalize probability rows, and process rows in
  chunks so 100k x 512 evaluations fit in memory.

References
----------
- Gneiting and Raftery, "Strictly Proper Scoring Rules, Prediction, and Estimation", JASA 2007:
  the CRPS (Section 4.2) and its kernel form CRPS(F, y) = E|X - y| - 0.5 E|X - X'| (eq. 21),
  and the logarithmic score (negative log-likelihood) as a proper scoring rule.
- Gneiting, Balabdaoui and Raftery, "Probabilistic forecasts, calibration and sharpness",
  JRSS-B 2007: central prediction-interval coverage as a calibration check.
- Klein and Moeschberger, "Survival Analysis", 2003: right-censored likelihood, where a
  censored observation contributes its survival probability P(Y >= c).
"""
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

# Quantiles written to prediction files (median and the 80% and 90% central intervals).
DEFAULT_QUANTILES = {"pred_median": 0.5, "pred_q05": 0.05, "pred_q10": 0.10, "pred_q90": 0.90, "pred_q95": 0.95}
_CHUNK_ROWS = 4096
_TINY = 1e-300


# --------------------------------------------------------------------------------------
# Bins
# --------------------------------------------------------------------------------------


def make_log_bins(cap: float = 2048, n_bins: int = 64) -> np.ndarray:
    """Bin edges: n_bins - 1 log-spaced finite bins over [1, cap) plus the overflow bin [cap, inf).

    Returns the n_bins edges np.geomspace(1, cap, n_bins); the last edge is the cap and
    starts the overflow bin, so the head needs exactly n_bins outputs. With cap = 2048 and
    64 bins each finite bin spans a factor of about 1.13 in length.
    """
    if n_bins < 2:
        raise ValueError("n_bins must be >= 2 (at least one finite bin plus the overflow bin)")
    if cap <= 1:
        raise ValueError("cap must exceed 1")
    edges = np.geomspace(1.0, float(cap), int(n_bins))
    edges[0], edges[-1] = 1.0, float(cap)  # exact endpoints regardless of NumPy version
    return edges


def _check_edges(edges) -> np.ndarray:
    e = np.asarray(edges, dtype=np.float64).reshape(-1)
    if e.size < 2 or not np.all(np.diff(e) > 0) or e[0] <= 0:
        raise ValueError("edges must be a strictly increasing positive array with >= 2 entries")
    return e


def bin_index(lengths, edges) -> np.ndarray:
    """Bin of each length: finite bin k with edges[k] <= y < edges[k+1], overflow for y >= cap.

    Lengths below edges[0] (e.g. an empty response) fall in bin 0. Returns int64.
    """
    e = _check_edges(edges)
    y = np.asarray(lengths, dtype=np.float64).reshape(-1)
    return np.clip(np.searchsorted(e, y, side="right") - 1, 0, e.size - 1).astype(np.int64)


def censored_flags(lengths, cap: float, censored=None) -> np.ndarray:
    """Boolean censoring flags: the given column (when present) OR length >= cap.

    The LMSYS logs have no flag, so censoring is derived from the cap. Generated data
    carries an explicit `censored` column (finish_reason == 'length'); lengths at or above
    the cap are censored either way because the head has no resolution beyond the cap.
    """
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


# --------------------------------------------------------------------------------------
# CDF, quantiles, mean
# --------------------------------------------------------------------------------------


def _as_probs(probs, n_bins: int) -> np.ndarray:
    """float64 [N, n_bins] with rows renormalized (softmax outputs saved as float32)."""
    P = np.asarray(probs, dtype=np.float64)
    if P.ndim == 1:
        P = P[None, :]
    if P.ndim != 2 or P.shape[1] != n_bins:
        raise ValueError(f"probs must have shape [N, {n_bins}] (one column per bin), got {P.shape}")
    P = np.clip(P, 0.0, None)
    return P / np.maximum(P.sum(axis=1, keepdims=True), _TINY)


def _mass_below_edges(P: np.ndarray) -> np.ndarray:
    """C[:, k] = total mass of bins below edge k (k = 0..B-1); C[:, B-1] = 1 - p_overflow."""
    return np.concatenate([np.zeros((P.shape[0], 1)), np.cumsum(P[:, :-1], axis=1)], axis=1)


def _finite_position(e: np.ndarray, z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Finite bin k and log-space fraction in [0, 1] of each point z (z >= cap -> last bin, 1)."""
    loge = np.log(e)
    k = np.clip(np.searchsorted(e, z, side="right") - 1, 0, e.size - 2)
    frac = (np.log(np.maximum(z, e[0])) - loge[k]) / (loge[k + 1] - loge[k])
    return k, np.clip(frac, 0.0, 1.0)


def probs_to_cdf_on_grid(probs, edges, grid) -> np.ndarray:
    """CDF F(z) at every grid point for every row, shape [N, G].

    Within a finite bin the CDF is linear in log(z) (length uniform in log space). F is 0
    below edges[0]; at and above the cap it equals 1 - p_overflow, because the overflow
    mass lies somewhere above the cap and the CDF is not resolved there.
    """
    e = _check_edges(edges)
    P = _as_probs(probs, e.size)
    z = np.asarray(grid, dtype=np.float64).reshape(-1)
    k, frac = _finite_position(e, z)
    F = _mass_below_edges(P)[:, k] + P[:, k] * frac[None, :]
    F[:, z < e[0]] = 0.0
    return F


def _cdf_at_rows(P: np.ndarray, e: np.ndarray, z: np.ndarray) -> np.ndarray:
    """F_i(z_i): each row's CDF at its own point (P already normalized)."""
    k, frac = _finite_position(e, z)
    r = np.arange(P.shape[0])
    F = _mass_below_edges(P)[r, k] + P[r, k] * frac
    return np.where(z < e[0], 0.0, F)


def quantiles(probs, edges, qs: float | Sequence[float]) -> np.ndarray:
    """Quantiles by log-linear interpolation inside the bin where the CDF crosses q.

    Returns shape [N, len(qs)] (or [N] for a scalar q). A quantile that falls in the
    overflow bin is reported as the cap, so upper quantiles are lower bounds when the
    predicted overflow mass is large.
    """
    e = _check_edges(edges)
    P = _as_probs(probs, e.size)
    scalar = np.ndim(qs) == 0
    q = np.atleast_1d(np.asarray(qs, dtype=np.float64))
    if np.any((q < 0) | (q > 1)):
        raise ValueError("quantile levels must lie in [0, 1]")
    loge = np.log(e)
    cum = np.cumsum(P, axis=1)
    below = cum - P  # mass strictly below each bin
    r = np.arange(P.shape[0])
    out = np.empty((P.shape[0], q.size))
    for j, qj in enumerate(q):
        b = np.minimum((cum < qj).sum(axis=1), e.size - 1)  # first bin whose cumulative mass reaches q
        frac = np.clip((qj - below[r, b]) / np.maximum(P[r, b], _TINY), 0.0, 1.0)
        bf = np.minimum(b, e.size - 2)
        z = np.exp(loge[bf] + frac * (loge[bf + 1] - loge[bf]))
        out[:, j] = np.where(b == e.size - 1, e[-1], z)
    return out[:, 0] if scalar else out


def mean_length(probs, edges, overflow_value: float | None = None) -> np.ndarray:
    """Predicted mean length sum_b p_b * rep_b, with geometric bin midpoints as representatives.

    The overflow bin is represented by the cap (or `overflow_value`), so whenever overflow
    mass is positive the mean is a LOWER BOUND on the mean of the uncensored length. The
    ranking it induces is still monotone in the predicted mass above every threshold.
    """
    e = _check_edges(edges)
    return _as_probs(probs, e.size) @ bin_representatives(e, overflow_value)


# --------------------------------------------------------------------------------------
# Scores: CRPS, coverage, NLL
# --------------------------------------------------------------------------------------


def _crps_grid(e: np.ndarray, cap: float, grid_size: int) -> np.ndarray:
    """Log-spaced grid on [1, cap], refined with the bin edges so CDF kinks fall on grid points."""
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
    """Continuous ranked probability score on [1, cap], in token units.

        CRPS(F, y) = integral_1^cap (F(z) - 1{z >= y})^2 dz        (Gneiting and Raftery 2007)

    Lower is better; CRPS is a strictly proper scoring rule and, unlike the log score, it
    is defined for point forecasts too, where it reduces to the absolute error. That makes
    distribution heads and point regressors (L1, MSE on log length) directly comparable.

    Args:
        probs_or_point: probabilities [N, n_bins] (rows over `edges`), or point predictions
            [N] in tokens (F = a step at the prediction; `edges` is then unused).
        y: observed lengths [N]. Censored rows (flag or y >= cap) only tell us y >= cap, so
            their indicator is 0 on the whole interval and CRPS = integral of F^2.
        edges, cap: bin edges and the cap (edges[-1] must equal cap for probabilities).
        grid_size: points of the log-spaced trapezoid grid (the bin edges are added).
        reduction: "mean" returns the average over rows, "none" the per-row scores.

    Point predictions are evaluated in closed form, |clip(yhat) - clip(y)| with both clipped
    to [1, cap] (censored y at cap), which is the exact value of the integral above for a step
    CDF. Probabilities use the trapezoid rule on the grid; the cell holding y is split at y
    (with F(y) evaluated exactly), so the indicator jump adds no discretization error and the
    remaining error comes only from the curvature of F within a cell (well below 0.1%).
    """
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
            # Split the cell [z_i, z_{i+1}) that contains y at y (uncensored rows only).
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
    """Share of observations inside the central interval [q_(0.5 - level/2), q_(0.5 + level/2)].

    A calibrated forecaster covers about `level` of the observations (Gneiting, Balabdaoui
    and Raftery 2007). A censored observation (only y >= cap is known) counts as inside iff
    the upper quantile reaches the cap; this is the only decidable case, and it slightly
    favors intervals that reach the cap when censoring is frequent. Pass a sequence of
    levels to get one coverage per level (used for calibration curves).
    """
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
    """Bin index and log weight of the target bin for the censored likelihood.

    Uncensored rows: the observed bin, weight 1. Censored rows with c = min(y, cap): the bin
    holding c, weighted by the share of that bin at or above c (log-uniform within the
    bin), plus every bin above it. For c = cap this is exactly the overflow bin.
    """
    cap = e[-1]
    c = np.where(cens, np.minimum(y, cap), y)
    b = bin_index(c, e)
    k, frac = _finite_position(e, c)
    frac = np.where(b == e.size - 1, 0.0, frac)
    log_keep = np.where(cens, np.log1p(-np.minimum(frac, 1.0 - 1e-12)), 0.0)
    return b, log_keep


def censored_nll(probs, y, edges, censored=None, reduction: str = "mean"):
    """Negative log-likelihood (nats) of the observed bins with right-censoring.

    -[(1 - c) log p_b(y) + c log P(Y >= y)]; for a censored row with y >= cap the second
    term is log p_overflow. This is the categorical log score over bins, so it is only
    comparable between models that share the same bins.
    """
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
        above = P[:, ::-1].cumsum(axis=1)[:, ::-1]  # mass of bins >= k
        surv_tail = np.where(bs + 1 < e.size, above[r, np.minimum(bs + 1, e.size - 1)], 0.0)
        lik = np.where(cs, np.exp(log_keep[s : s + _CHUNK_ROWS]) * P[r, bs] + surv_tail, P[r, bs])
        out[s : s + _CHUNK_ROWS] = -np.log(np.maximum(lik, 1e-30))
    if reduction == "none":
        return out
    return float(out.mean()) if out.size else float("nan")


def censored_nll_torch(logits, lengths, censored=None, edges=None):
    """Censored NLL of a binned length head, averaged over the batch (training loss).

        loss = -mean_i [ (1 - c_i) log p_{b(y_i)} + c_i log P(Y >= y_i) ],

    with p = softmax(logits) over len(edges) bins; for censored rows at the cap the survival
    term is log p_overflow. The loss is computed from log_softmax in float32, so it is safe
    with fp16/bf16 autocast logits. Bin assignment uses float64 NumPy on the host, identical
    to the evaluation code; `lengths` and `censored` are expected on the CPU (as delivered by
    the DataLoader), so this adds no device synchronization.
    """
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
