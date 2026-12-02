"""Training losses for response-length prediction and ranking."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from lenrank.dist import censored_nll_torch

__all__ = [
    "pair_mask",
    "mse_log_loss",
    "pairwise_logistic_loss",
    "listmle_loss",
    "make_bucket_edges",
    "assign_buckets",
    "bucket_ce_loss",
    "bucket_expected_score",
    "l1_loss",
    "dist_nll_loss",
]


def _as_float_vector(x: torch.Tensor, device: torch.device | None = None) -> torch.Tensor:
    """Flatten to a float32 vector."""
    x = torch.as_tensor(x)
    if device is not None:
        x = x.to(device)
    return x.reshape(-1).to(torch.float32)


def _same_group(group: torch.Tensor | None, device: torch.device) -> torch.Tensor | None:
    """True where two items share a group id."""
    if group is None:
        return None
    g = torch.as_tensor(group).to(device).reshape(-1)
    return g[:, None] == g[None, :]


def pair_mask(lengths: torch.Tensor, group: torch.Tensor | None = None) -> torch.Tensor:
    """Mask of valid ordered pairs."""
    L = _as_float_vector(lengths)
    mask = L[:, None] < L[None, :]
    same = _same_group(group, L.device)
    if same is not None:
        mask = mask & same
    return mask


def mse_log_loss(
    scores: torch.Tensor, lengths: torch.Tensor, mean: float = 0.0, std: float = 1.0
) -> torch.Tensor:
    """Mean squared error between the score and the standardized log length."""
    s = _as_float_vector(scores)
    L = _as_float_vector(lengths, s.device)
    target = (torch.log1p(L) - float(mean)) / float(std)
    return F.mse_loss(s, target)


def pairwise_logistic_loss(
    scores: torch.Tensor,
    lengths: torch.Tensor,
    weighted: bool = False,
    group: torch.Tensor | None = None,
    eps: float = 1e-12,
) -> torch.Tensor:
    """Pairwise logistic (RankNet) loss, optionally latency-weighted."""
    s = _as_float_vector(scores)
    L = _as_float_vector(lengths, s.device)
    mask = pair_mask(L, group)
    per_pair = F.softplus(s[:, None] - s[None, :])
    if weighted:
        w = (L[None, :] - L[:, None]) * mask
    else:
        w = mask.to(torch.float32)
    w = w / w.sum().clamp_min(eps)
    return (w * per_pair).sum()


def listmle_loss(
    scores: torch.Tensor, lengths: torch.Tensor, group: torch.Tensor | None = None
) -> torch.Tensor:
    """ListMLE: negative Plackett-Luce log-likelihood of the length-sorted permutation."""
    s = _as_float_vector(scores)
    L = _as_float_vector(lengths, s.device)
    n = s.numel()
    tie = torch.randperm(n).to(s.device)
    longer = L[:, None] > L[None, :]
    tied_after = (L[:, None] == L[None, :]) & (tie[None, :] >= tie[:, None])
    after = longer | tied_after
    same = _same_group(group, s.device)
    if same is not None:
        after = after & same
        in_list = (same.sum(dim=1) >= 2).to(torch.float32)
    else:
        in_list = torch.full((n,), float(n >= 2), device=s.device)
    masked = torch.where(after, s[None, :], float("-inf"))
    nll = torch.logsumexp(masked, dim=1) - s
    return (nll * in_list).sum() / in_list.sum().clamp_min(1.0)


def make_bucket_edges(train_lengths, n_buckets: int = 10, mode: str = "quantile") -> np.ndarray:
    """Bucket edges fit on training lengths."""
    L = np.asarray(train_lengths, dtype=np.float64).reshape(-1)
    if L.size == 0:
        raise ValueError("make_bucket_edges needs at least one training length")
    if n_buckets < 2:
        return np.zeros(0, dtype=np.float64)
    if mode == "quantile":
        edges = np.unique(np.quantile(L, np.linspace(0.0, 1.0, n_buckets + 1)[1:-1]))
        edges = edges[edges < L.max()]
    elif mode == "uniform":
        edges = np.linspace(L.min(), L.max(), n_buckets + 1)[1:-1]
    else:
        raise ValueError(f"unknown bucket mode {mode!r}; use 'quantile' or 'uniform'")
    return edges.astype(np.float64)


def assign_buckets(lengths, edges):
    """Bucket index for each length."""
    if isinstance(lengths, torch.Tensor):
        e = torch.as_tensor(np.asarray(edges, dtype=np.float32), device=lengths.device)
        return torch.bucketize(lengths.to(torch.float32), e, right=False).to(torch.int64)
    return np.searchsorted(np.asarray(edges, dtype=np.float64), np.asarray(lengths, np.float64), side="left").astype(np.int64)


def bucket_ce_loss(logits: torch.Tensor, bucket_ids: torch.Tensor) -> torch.Tensor:
    """Cross-entropy over length buckets (logits of shape (B, K), targets in [0, K))."""
    return F.cross_entropy(logits.to(torch.float32), bucket_ids.to(logits.device, torch.int64))


def bucket_expected_score(logits: torch.Tensor) -> torch.Tensor:
    """Expected bucket index under the softmax, a continuous score for ranking."""
    p = torch.softmax(logits.to(torch.float32), dim=-1)
    k = torch.arange(p.shape[-1], device=p.device, dtype=torch.float32)
    return (p * k).sum(dim=-1)


def l1_loss(scores: torch.Tensor, lengths: torch.Tensor, scale: float = 1.0, cap: float | None = None) -> torch.Tensor:
    """Mean absolute error on the scaled length."""
    s = _as_float_vector(scores)
    L = _as_float_vector(lengths, s.device)
    if cap is not None:
        L = L.clamp(max=float(cap))
    return (s - L / float(scale)).abs().mean()


def dist_nll_loss(logits: torch.Tensor, lengths: torch.Tensor, censored: torch.Tensor | None, edges) -> torch.Tensor:
    """Censored negative log-likelihood of the binned head."""
    return censored_nll_torch(logits, lengths, censored, edges)
