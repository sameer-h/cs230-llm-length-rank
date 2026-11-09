"""Unit tests for lenrank.losses (CPU, fast)."""
from __future__ import annotations

import itertools
import math

import numpy as np
import pytest
import torch

from lenrank import dist as D
from lenrank import losses as L


# ----------------------------------------------------------------------------- references


def ref_pairwise(s, lengths, weighted, group=None) -> float:
    """Loop-based reference for pairwise_logistic_loss."""
    s, lengths = np.asarray(s, float), np.asarray(lengths, float)
    g = np.zeros(len(s)) if group is None else np.asarray(group)
    num = den = 0.0
    for i in range(len(s)):
        for j in range(len(s)):
            if lengths[i] < lengths[j] and g[i] == g[j]:
                w = lengths[j] - lengths[i] if weighted else 1.0
                num += w * math.log1p(math.exp(s[i] - s[j]))
                den += w
    return num / den if den > 0 else 0.0


def ref_listmle_nll(s, perm) -> float:
    """-log Plackett-Luce probability of `perm` (item ids, first = top) under scores s."""
    s = np.asarray(s, float)
    nll = 0.0
    for k in range(len(perm)):
        rest = s[list(perm[k:])]
        nll += math.log(np.exp(rest).sum()) - s[perm[k]]
    return nll


def ref_listmle(s, lengths, group=None) -> float:
    """ListMLE averaged over items in lists of size >= 2 (distinct lengths within groups)."""
    s, lengths = np.asarray(s, float), np.asarray(lengths, float)
    g = np.zeros(len(s)) if group is None else np.asarray(group)
    total, count = 0.0, 0
    for k in np.unique(g):
        idx = np.flatnonzero(g == k)
        if len(idx) < 2:
            continue
        perm = idx[np.argsort(-lengths[idx], kind="stable")]
        total += ref_listmle_nll(s, perm)
        count += len(idx)
    return total / max(count, 1)


def t(x, dtype=torch.float32, grad=False):
    return torch.tensor(x, dtype=dtype, requires_grad=grad)


# ----------------------------------------------------------------------------- pairwise


def test_pair_mask_orientation_and_groups():
    lengths = t([3.0, 1.0, 2.0, 2.0])
    m = L.pair_mask(lengths)
    assert m[1, 0] and m[1, 2] and m[2, 0] and not m[0, 1]
    assert not m[2, 3] and not m[3, 2], "equal lengths never form a pair"
    mg = L.pair_mask(lengths, torch.tensor([0, 0, 1, 1]))
    assert mg[1, 0] and not mg[1, 2]
    assert int(mg.sum()) == 1


@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("use_group", [False, True])
def test_pairwise_matches_loop_reference(weighted, use_group):
    rng = np.random.default_rng(0)
    for _ in range(5):
        n = 12
        s = rng.normal(size=n) * 2
        lengths = rng.integers(1, 6, size=n).astype(float)  # many ties
        group = rng.integers(0, 3, size=n) if use_group else None
        got = L.pairwise_logistic_loss(t(s), t(lengths), weighted=weighted,
                                       group=None if group is None else torch.tensor(group)).item()
        assert got == pytest.approx(ref_pairwise(s, lengths, weighted, group), rel=1e-5, abs=1e-6)


def test_weighted_equals_unweighted_when_all_gaps_equal():
    lengths = t([10.0, 20.0, 10.0, 20.0, 20.0, 10.0])  # every valid pair has gap 10
    s = t([0.3, -1.2, 2.0, 0.1, 0.7, -0.4])
    a = L.pairwise_logistic_loss(s, lengths, weighted=False)
    b = L.pairwise_logistic_loss(s, lengths, weighted=True)
    assert a.item() == pytest.approx(b.item(), rel=1e-6)


def test_weighted_upweights_large_gaps():
    # Two misordered pairs: a small-gap pair and a large-gap pair. The weighted loss
    # penalizes the large-gap mistake more than the unweighted loss does.
    lengths = t([1.0, 2.0, 100.0])
    s = t([0.0, 0.0, -1.0])  # item 2 (longest) gets the lowest score
    s_w = s.clone().requires_grad_()
    s_u = s.clone().requires_grad_()
    L.pairwise_logistic_loss(s_w, lengths, weighted=True).backward()
    L.pairwise_logistic_loss(s_u, lengths, weighted=False).backward()
    # the push on the longest item's score is stronger under latency weighting
    assert s_w.grad[2] < s_u.grad[2] < 0


@pytest.mark.parametrize("loss", ["pairwise", "pairwise_weighted", "listmle", "mse_log", "l1"])
def test_loss_lower_when_scores_follow_lengths(loss):
    lengths = t([5.0, 50.0, 500.0, 20.0, 200.0])
    good = torch.log1p(lengths)
    good = (good - good.mean()) / good.std(unbiased=False)
    bad = -good
    mean, std = float(torch.log1p(lengths).mean()), float(torch.log1p(lengths).std(unbiased=False))

    def f(s):
        if loss == "pairwise":
            return L.pairwise_logistic_loss(s, lengths)
        if loss == "pairwise_weighted":
            return L.pairwise_logistic_loss(s, lengths, weighted=True)
        if loss == "listmle":
            return L.listmle_loss(s, lengths)
        if loss == "l1":
            return L.l1_loss(s, lengths, scale=100.0)
        return L.mse_log_loss(s, lengths, mean, std)

    if loss == "l1":
        good, bad = lengths / 100.0, (lengths / 100.0).flip(0)
    assert f(good).item() < f(bad).item()
    if loss in ("mse_log", "l1"):
        assert f(good).item() == pytest.approx(0.0, abs=1e-6)


def test_group_masking_ignores_cross_group_order():
    lengths = t([1.0, 2.0, 3.0, 4.0])
    group = torch.tensor([0, 0, 1, 1])
    s1 = t([0.0, 1.0, -5.0, -4.0])  # group 1 scored below group 0: cross-group "misorders"
    s2 = t([0.0, 1.0, 10.0, 11.0])  # same within-group gaps, cross-group correct
    for fn in (
        lambda s: L.pairwise_logistic_loss(s, lengths, group=group),
        lambda s: L.pairwise_logistic_loss(s, lengths, weighted=True, group=group),
        lambda s: L.listmle_loss(s, lengths, group=group),
    ):
        assert fn(s1).item() == pytest.approx(fn(s2).item(), rel=1e-6)
    # without groups the cross-group misorder is penalized
    assert L.pairwise_logistic_loss(s1, lengths).item() > L.pairwise_logistic_loss(s2, lengths).item()


@pytest.mark.parametrize("case", ["equal_lengths", "singleton_groups"])
def test_no_valid_pairs_returns_zero_with_grad(case):
    s = t([0.5, -0.2, 1.3], grad=True)
    if case == "equal_lengths":
        lengths, group = t([7.0, 7.0, 7.0]), None
    else:
        lengths, group = t([1.0, 2.0, 3.0]), torch.tensor([0, 1, 2])
    losses = [
        L.pairwise_logistic_loss(s, lengths, group=group),
        L.pairwise_logistic_loss(s, lengths, weighted=True, group=group),
    ]
    if case == "singleton_groups":
        losses.append(L.listmle_loss(s, lengths, group=group))
    for loss in losses:
        assert loss.item() == 0.0
        assert loss.requires_grad
        (g,) = torch.autograd.grad(loss, s)
        assert torch.all(g == 0)


def test_gradients_flow_for_every_loss():
    torch.manual_seed(0)
    n = 16
    lengths = torch.randint(1, 1000, (n,)).float()
    group = torch.randint(0, 2, (n,))
    for name in ["mse_log", "pairwise", "pairwise_weighted", "listmle", "bucket", "l1", "dist"]:
        if name == "bucket":
            x = torch.randn(n, 10, requires_grad=True)
            edges = L.make_bucket_edges(lengths.numpy(), 10)
            loss = L.bucket_ce_loss(x, L.assign_buckets(lengths, edges))
        elif name == "dist":
            x = torch.randn(n, 64, requires_grad=True)
            loss = L.dist_nll_loss(x, lengths * 3, lengths > 800, D.make_log_bins(2048, 64))
        else:
            x = torch.randn(n, requires_grad=True)
            loss = {
                "mse_log": lambda: L.mse_log_loss(x, lengths, 5.0, 1.5),
                "pairwise": lambda: L.pairwise_logistic_loss(x, lengths, group=group),
                "pairwise_weighted": lambda: L.pairwise_logistic_loss(x, lengths, weighted=True, group=group),
                "listmle": lambda: L.listmle_loss(x, lengths, group=group),
                "l1": lambda: L.l1_loss(x, lengths, scale=300.0, cap=512),
            }[name]()
        loss.backward()
        assert torch.isfinite(loss) and torch.isfinite(x.grad).all(), name
        assert x.grad.abs().sum() > 0, name


def test_numerically_stable_for_extreme_scores_and_bf16():
    lengths = t([1.0, 10.0, 100.0, 1000.0, 5000.0])
    s = t([1e4, -1e4, 3e4, -3e4, 0.0], grad=True)
    for loss in (
        L.pairwise_logistic_loss(s, lengths, weighted=True),
        L.pairwise_logistic_loss(s, lengths),
        L.listmle_loss(s, lengths),
    ):
        (g,) = torch.autograd.grad(loss, s)
        assert torch.isfinite(loss) and torch.isfinite(g).all()
    sb = t([0.1, 0.2, 0.3, 0.4, 0.5]).to(torch.bfloat16).requires_grad_()
    out = L.pairwise_logistic_loss(sb, lengths, weighted=True)
    assert out.dtype == torch.float32
    out.backward()
    assert sb.grad is not None and sb.grad.dtype == torch.bfloat16


def test_weighted_misorder_equals_extra_waiting_of_batch_schedule():
    """The motivating identity: sum of gaps over misordered pairs = extra total completion time."""
    rng = np.random.default_rng(1)
    lengths = rng.integers(1, 200, size=30).astype(float)
    s = rng.normal(size=30)
    total = lambda order: np.cumsum(lengths[order]).sum()  # noqa: E731  (sum of completion times)
    extra = total(np.argsort(s)) - total(np.argsort(lengths))
    dL = lengths[None, :] - lengths[:, None]
    misordered = (dL > 0) & (s[:, None] > s[None, :])  # i shorter but scored higher than j
    assert extra == pytest.approx((dL * misordered).sum())


def test_l1_loss_scale_and_cap():
    lengths = t([10.0, 200.0, 5000.0])
    s = t([0.2, 1.0, 3.0], grad=True)
    loss = L.l1_loss(s, lengths, scale=100.0, cap=2048)
    # targets 0.1, 2.0, 20.48 (clipped at the cap)
    assert loss.item() == pytest.approx((0.1 + 1.0 + 17.48) / 3, rel=1e-6)
    loss.backward()
    np.testing.assert_allclose(s.grad.numpy(), [1 / 3, -1 / 3, -1 / 3], rtol=1e-6)
    no_cap = L.l1_loss(t([0.0, 0.0, 0.0]), lengths, scale=100.0)
    assert no_cap.item() == pytest.approx((0.1 + 2.0 + 50.0) / 3, rel=1e-6)
    half = L.l1_loss(t([0.1, 2.0, 20.0]).to(torch.float16), lengths, scale=100.0, cap=2048)
    assert half.dtype == torch.float32


def test_dist_nll_loss_wraps_censored_nll():
    edges = D.make_log_bins(2048, 64)
    logits = torch.randn(5, 64)
    y = torch.tensor([3.0, 90.0, 2500.0, 2048.0, 700.0])
    cens = torch.tensor([False, False, False, True, True])
    a = L.dist_nll_loss(logits, y, cens, edges)
    b = D.censored_nll_torch(logits, y, cens, edges)
    assert a.item() == b.item()
    p = torch.softmax(logits, -1).numpy()
    assert a.item() == pytest.approx(D.censored_nll(p, y.numpy(), edges, cens.numpy()), rel=1e-5)


# ----------------------------------------------------------------------------- ListMLE


def test_listmle_matches_bruteforce():
    rng = np.random.default_rng(2)
    for _ in range(5):
        n = 7
        s = rng.normal(size=n)
        lengths = rng.permutation(n).astype(float) * 10 + 1  # distinct
        got = L.listmle_loss(t(s), t(lengths)).item()
        assert got == pytest.approx(ref_listmle(s, lengths), rel=1e-5)
        group = np.array([0, 0, 0, 1, 1, 2, 1])
        got_g = L.listmle_loss(t(s), t(lengths), group=torch.tensor(group)).item()
        assert got_g == pytest.approx(ref_listmle(s, lengths, group), rel=1e-5)


def test_listmle_is_a_normalized_plackett_luce_likelihood():
    s = np.array([0.4, -1.0, 2.0, 0.3])
    n = len(s)
    total = 0.0
    for perm in itertools.permutations(range(n)):
        lengths = np.empty(n)
        lengths[list(perm)] = np.arange(n, 0, -1)  # perm[0] is the longest
        total += math.exp(-n * L.listmle_loss(t(s), t(lengths)).item())
    assert total == pytest.approx(1.0, rel=1e-5)


def test_listmle_tie_break_picks_a_valid_permutation():
    s = np.array([0.5, -0.5, 1.0, 0.0])
    lengths = np.array([3.0, 3.0, 1.0, 5.0])
    valid = {
        round(ref_listmle_nll(s, p) / 4, 6)
        for p in [(3, 0, 1, 2), (3, 1, 0, 2)]
    }
    torch.manual_seed(0)
    seen = {round(L.listmle_loss(t(s), t(lengths)).item(), 6) for _ in range(30)}
    assert len(seen) == 2, "both tie orders should occur with random tie breaking"
    for x in seen:
        assert any(abs(x - v) < 1e-5 for v in valid)


# ----------------------------------------------------------------------------- buckets


def test_quantile_bucket_edges_equal_mass():
    rng = np.random.default_rng(0)
    lengths = rng.lognormal(5, 1, size=10_000).round() + 1
    edges = L.make_bucket_edges(lengths, 10, "quantile")
    ids = L.assign_buckets(lengths, edges)
    counts = np.bincount(ids, minlength=len(edges) + 1)
    assert len(edges) == 9
    assert counts.min() > 0.08 * len(lengths) and counts.max() < 0.12 * len(lengths)


def test_bucket_edges_with_heavy_ties_have_no_empty_bucket():
    lengths = np.array([1] * 500 + list(range(2, 502)) + [512] * 300, dtype=float)
    edges = L.make_bucket_edges(lengths, 10, "quantile")
    ids = L.assign_buckets(lengths, edges)
    assert np.all(np.diff(edges) > 0)
    assert np.all(np.bincount(ids, minlength=len(edges) + 1) > 0)


def test_uniform_bucket_edges_and_assignment_rules():
    edges = L.make_bucket_edges(np.array([0.0, 100.0]), 10, "uniform")
    np.testing.assert_allclose(edges, np.arange(10, 100, 10))
    x = np.array([0.0, 10.0, 10.5, 99.0, 100.0, 1e6])
    ids = L.assign_buckets(x, edges)
    np.testing.assert_array_equal(ids, [0, 0, 1, 9, 9, 9])  # a length equal to an edge goes low
    np.testing.assert_array_equal(L.assign_buckets(torch.tensor(x, dtype=torch.float32), edges).numpy(), ids)


def test_bucket_ce_and_expected_score():
    ids = torch.tensor([0, 3, 9])
    good = torch.full((3, 10), -5.0)
    good[torch.arange(3), ids] = 5.0
    bad = torch.roll(good, shifts=4, dims=1)
    assert L.bucket_ce_loss(good, ids) < L.bucket_ce_loss(bad, ids)
    e = L.bucket_expected_score(good)
    assert torch.all(e[1:] > e[:-1]) and e.min() >= 0 and e.max() <= 9
    assert L.bucket_expected_score(torch.zeros(1, 10)).item() == pytest.approx(4.5)
