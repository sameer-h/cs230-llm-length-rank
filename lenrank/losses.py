"""Training losses for response-length prediction and ranking.

Score convention: a HIGHER score means a LONGER predicted response; a scheduler serves the
lowest score first.

Every pairwise or listwise loss is vectorized over the B x B pair matrix of a batch (no
Python loops over pairs), accepts an optional `group` tensor so that pairs only form between
requests answered by the same LLM, and accumulates in float32 so it is safe under bf16
autocast. When a batch has no valid pair the losses return an exact zero that is still
attached to the graph, so `loss.backward()` never fails and no host sync is needed to check.

References
----------
- Burges et al., "Learning to Rank using Gradient Descent" (RankNet), ICML 2005:
  pairwise logistic loss on score differences.
- Burges, Ragno, Le, "Learning to Rank with Nonsmooth Cost Functions" (LambdaRank), NeurIPS 2006:
  weighting each pair by the change in the target metric when the pair is swapped.
- Xia et al., "Listwise Approach to Learning to Rank: Theory and Algorithm" (ListMLE), ICML 2008.
- Fu et al., "Efficient LLM Scheduling by Learning to Rank", NeurIPS 2024: ListMLE on
  response lengths for shortest-job-first LLM serving.
- Jin et al., "S3: Increasing GPU Utilization during Generative Inference for Higher
  Throughput", NeurIPS 2023: response length predicted as a class over length buckets.
- Qiu et al., "Efficient Interactive LLM Serving with Proxy Model-based Sequence Length
  Prediction" (SSJF), 2024: L1 regression of the response length from the prompt.
- Gneiting and Raftery, "Strictly Proper Scoring Rules, Prediction, and Estimation", JASA 2007:
  the log score (negative log-likelihood) of the binned length head is a proper scoring rule.
"""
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
    """Flatten to shape (B,) as float32 (float64 is not available on Apple MPS)."""
    x = torch.as_tensor(x)
    if device is not None:
        x = x.to(device)
    return x.reshape(-1).to(torch.float32)


def _same_group(group: torch.Tensor | None, device: torch.device) -> torch.Tensor | None:
    """B x B boolean matrix, True where items i and j share a group id."""
    if group is None:
        return None
    g = torch.as_tensor(group).to(device).reshape(-1)
    return g[:, None] == g[None, :]


def pair_mask(lengths: torch.Tensor, group: torch.Tensor | None = None) -> torch.Tensor:
    """Valid ordered pairs: mask[i, j] is True iff L_i < L_j (and group_i == group_j).

    Pairs with equal lengths carry no ordering information and are excluded.
    """
    L = _as_float_vector(lengths)
    mask = L[:, None] < L[None, :]
    same = _same_group(group, L.device)
    if same is not None:
        mask = mask & same
    return mask


def mse_log_loss(
    scores: torch.Tensor, lengths: torch.Tensor, mean: float = 0.0, std: float = 1.0
) -> torch.Tensor:
    """Mean squared error between the score and the standardized log length.

    Target: (log(1 + L) - mean) / std, where mean and std are computed on the training
    split. Regressing log length is the usual pointwise baseline for length prediction.
    """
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
    """Pairwise logistic (RankNet) loss, optionally latency-weighted.

    Over valid pairs (i, j) with L_i < L_j (same group when `group` is given), the per-pair
    loss is softplus(s_i - s_j) = log(1 + exp(s_i - s_j)), which is small when the shorter
    request i receives the lower score.

    - weighted=False: plain mean over valid pairs (w_ij = 1).
    - weighted=True: w_ij = (L_j - L_i) / sum over valid pairs (L_l - L_k).

    Why the gap weight: if a batch is served one request at a time in score order, its total
    completion time is sum_i L_i + sum over pairs of the length of whichever request goes
    first. Serving the longer request j before the shorter i therefore adds exactly
    L_j - L_i of waiting relative to shortest-first. The weighted loss is a smooth surrogate
    of that extra waiting, in the spirit of LambdaRank's metric-change pair weights.
    Normalizing by the batch's total gap makes every batch a weighted average, so batches
    from long-response models do not dominate the gradient.

    Numerics: softplus is evaluated in float32 (stable for large |s_i - s_j|), and the
    empty-pair case returns 0 * (finite) without a data-dependent branch.
    """
    s = _as_float_vector(scores)
    L = _as_float_vector(lengths, s.device)
    mask = pair_mask(L, group)
    per_pair = F.softplus(s[:, None] - s[None, :])  # entry [i, j] = log(1 + exp(s_i - s_j))
    if weighted:
        w = (L[None, :] - L[:, None]) * mask  # gap L_j - L_i on valid pairs, else 0
    else:
        w = mask.to(torch.float32)
    w = w / w.sum().clamp_min(eps)
    return (w * per_pair).sum()


def listmle_loss(
    scores: torch.Tensor, lengths: torch.Tensor, group: torch.Tensor | None = None
) -> torch.Tensor:
    """ListMLE: negative Plackett-Luce log-likelihood of the length-sorted permutation.

    The target permutation pi lists items from longest to shortest (higher score = longer),
    with ties broken uniformly at random. With position k holding item pi(k),

        -log P(pi | s) = sum_k [ log sum_{m >= k} exp(s_pi(m)) - s_pi(k) ].

    Vectorized form: after[i, m] is True when item m is placed at or after item i in pi
    (L_m < L_i, or equal lengths and m after i in the random tie order). Row i of the masked
    logsumexp is then the normalizer for item i's position. With `group`, each group is its
    own list (the mask is intersected with same-group). The result is averaged over items
    that belong to lists of size >= 2 (a singleton list has likelihood 1 and no signal).
    """
    s = _as_float_vector(scores)
    L = _as_float_vector(lengths, s.device)
    n = s.numel()
    tie = torch.randperm(n).to(s.device)  # random tie break, generated on CPU for MPS safety
    longer = L[:, None] > L[None, :]
    tied_after = (L[:, None] == L[None, :]) & (tie[None, :] >= tie[:, None])
    after = longer | tied_after  # includes the diagonal, so no row is empty
    same = _same_group(group, s.device)
    if same is not None:
        after = after & same
        in_list = (same.sum(dim=1) >= 2).to(torch.float32)
    else:
        in_list = torch.full((n,), float(n >= 2), device=s.device)
    masked = torch.where(after, s[None, :], float("-inf"))
    nll = torch.logsumexp(masked, dim=1) - s
    return (nll * in_list).sum() / in_list.sum().clamp_min(1.0)


# --------------------------------------------------------------------------------------
# Length buckets (S3, Jin et al. 2023)
# --------------------------------------------------------------------------------------


def make_bucket_edges(train_lengths, n_buckets: int = 10, mode: str = "quantile") -> np.ndarray:
    """Interior bucket edges fit on training lengths.

    Returns a sorted float64 array of at most n_buckets - 1 edges; bucket k holds lengths in
    (edge_{k-1}, edge_k] (see `assign_buckets`), so the number of classes is len(edges) + 1.

    - "quantile": equal-mass buckets. Duplicate quantiles (heavy ties) are merged, so the
      class count can be below n_buckets; no bucket is empty on the training data.
    - "uniform": equal-width buckets between the min and max training length, as in S3.
    """
    L = np.asarray(train_lengths, dtype=np.float64).reshape(-1)
    if L.size == 0:
        raise ValueError("make_bucket_edges needs at least one training length")
    if n_buckets < 2:
        return np.zeros(0, dtype=np.float64)
    if mode == "quantile":
        edges = np.unique(np.quantile(L, np.linspace(0.0, 1.0, n_buckets + 1)[1:-1]))
        edges = edges[edges < L.max()]  # an edge at the max would leave the top bucket empty
    elif mode == "uniform":
        edges = np.linspace(L.min(), L.max(), n_buckets + 1)[1:-1]
    else:
        raise ValueError(f"unknown bucket mode {mode!r}; use 'quantile' or 'uniform'")
    return edges.astype(np.float64)


def assign_buckets(lengths, edges):
    """Bucket index for each length: the number of edges strictly below it.

    A length equal to an edge goes to the lower bucket. Accepts NumPy arrays (returns int64
    array) or torch tensors (returns int64 tensor on the same device).
    """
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


# --------------------------------------------------------------------------------------
# L1 regression (SSJF, Qiu et al. 2024) and the binned distribution head
# --------------------------------------------------------------------------------------


def l1_loss(scores: torch.Tensor, lengths: torch.Tensor, scale: float = 1.0, cap: float | None = None) -> torch.Tensor:
    """Mean absolute error |s - y / scale|; the prediction in tokens is s * scale.

    `scale` (the training mean length) keeps the target of order one. With `cap`, targets
    are clipped at the cap: the L1 minimizer is the conditional median, which right-censoring
    at the cap leaves unchanged whenever the median is below the cap, and the clipped target
    matches the CRPS evaluation range [1, cap].
    """
    s = _as_float_vector(scores)
    L = _as_float_vector(lengths, s.device)
    if cap is not None:
        L = L.clamp(max=float(cap))
    return (s - L / float(scale)).abs().mean()


def dist_nll_loss(logits: torch.Tensor, lengths: torch.Tensor, censored: torch.Tensor | None, edges) -> torch.Tensor:
    """Censored negative log-likelihood of the length-bin head (see `lenrank.dist`).

    logits: (B, n_bins) with n_bins = len(edges); censored rows contribute log P(Y >= y),
    which is log p(overflow) for responses that hit the cap.
    """
    return censored_nll_torch(logits, lengths, censored, edges)
