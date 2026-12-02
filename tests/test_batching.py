"""Checks for the continuous-batching simulator.

Every scheduling feature is compared with something that has a known answer: the existing
single-server simulator, queueing formulas, or a slow step-by-step reference written here.
"""
import math

import numpy as np
import pytest

from lenrank.sim import batching as bt
from lenrank.sim import gittins as gt
from lenrank.sim.simulator import simulate_queue


# --------------------------------------------------------------------------------------
# Slow reference: integer time steps, one decision per step
# --------------------------------------------------------------------------------------
def reference(arr, length, n_slots, rank, preemptive, prompt=None, cost=0, charge="none",
              pick=None, commit=None, scale=1):
    """Unit-step simulator for integer inputs. `rank(j, age, setup)`; lower runs first.

    charge: what a challenger pays for the recompute its preemption would cause ("none", "own":
    once, "queue": once per waiting request per slot). commit(j, age, setup): optional second
    ordering of the waiting requests; its first request is also considered as a challenger.
    """
    n = len(arr)
    prompt = [0] * n if prompt is None else prompt
    age, setup = [0] * n, [cost * prompt[j] for j in range(n)]
    seq, counter = [0] * n, 0
    waiting, running, done = [], [], [None] * n
    preempted = [0] * n
    t, nxt = 0, 0
    order = sorted(range(n), key=lambda j: (arr[j], j))
    while any(d is None for d in done):
        while nxt < n and arr[order[nxt]] <= t:
            j = order[nxt]
            counter += 1
            seq[j] = counter
            waiting.append(j)
            nxt += 1

        def take():
            if pick is not None:
                j = pick(waiting, t, n_slots)
            else:
                j = min(waiting, key=lambda i: (rank(i, age[i], setup[i]), seq[i]))
            waiting.remove(j)
            return j

        while len(running) < n_slots and waiting:
            running.append(take())
        while preemptive and waiting:
            i = min(waiting, key=lambda q: (rank(q, age[q], setup[q]), seq[q]))
            v = max(running, key=lambda q: (rank(q, age[q], setup[q]), q))
            if not rank(i, age[i], setup[i]) < rank(v, age[v], setup[v]):
                break
            extra = cost * (prompt[v] + age[v]) * {"none": 0, "own": 1, "queue": scale * len(waiting) / n_slots}[charge]
            if commit is not None and extra > 0:
                other = min(waiting, key=lambda q: (commit(q, age[q], setup[q]), seq[q]))
                if rank(other, age[other], setup[other] + extra) < rank(i, age[i], setup[i] + extra):
                    i = other
            if not rank(i, age[i], setup[i] + extra) < rank(v, age[v], setup[v]):
                break
            running.remove(v)
            setup[v] = cost * (prompt[v] + age[v])
            preempted[v] += 1
            counter += 1
            seq[v] = counter
            waiting.append(v)
            waiting.remove(i)
            running.append(i)
        for j in list(running):
            if setup[j] > 0:
                setup[j] -= 1
            else:
                age[j] += 1
            if setup[j] == 0 and age[j] >= length[j]:
                done[j] = t + 1
                running.remove(j)
        t += 1
    return np.array(done, dtype=float), np.array(preempted)


def integer_workload(seed, n=60, horizon=150, max_len=12):
    rng = np.random.default_rng(seed)
    arr = np.sort(rng.integers(0, horizon, n))
    length = rng.integers(1, max_len + 1, n)
    prompt = rng.integers(1, 6, n)
    return arr, length, prompt


def mixed_workload(seed, n=60, load=0.8):
    """Mostly short requests with a few long ones, so that preemption pays even when it is charged."""
    rng = np.random.default_rng(seed)
    length = np.where(rng.random(n) < 0.2, rng.integers(100, 400, n), rng.integers(1, 12, n))
    arr = np.sort(rng.integers(0, int(n * length.mean() / load), n))
    prompt = rng.integers(1, 4, n)
    return arr, length, prompt


# --------------------------------------------------------------------------------------
# Non-preemptive single slot: same sample path as the existing simulator
# --------------------------------------------------------------------------------------
@pytest.mark.parametrize("kind", ["fcfs", "priority"])
def test_single_slot_matches_existing_simulator(kind):
    rng = np.random.default_rng(0)
    n = 2000
    arr = np.cumsum(rng.exponential(1.0, n))
    service = rng.exponential(0.8, n)
    key = arr if kind == "fcfs" else rng.random(n)
    res = bt.simulate(arr, service, bt.Static(key))
    np.testing.assert_allclose(res.completion, simulate_queue(arr, service, key), rtol=0, atol=1e-7)
    assert res.preemptions.sum() == 0


# --------------------------------------------------------------------------------------
# Preemption, several slots and recompute cost: same schedule as the reference
# --------------------------------------------------------------------------------------
@pytest.mark.parametrize("n_slots", [1, 3])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_srpt_matches_reference(n_slots, seed):
    arr, length, _ = integer_workload(seed)
    rank = lambda j, age, setup: max(length[j] - age, 0) + setup
    want, want_pre = reference(arr, length, n_slots, rank, preemptive=True)
    res = bt.simulate(arr, length, bt.Remaining(length), n_slots=n_slots)
    np.testing.assert_allclose(res.completion, want)
    np.testing.assert_array_equal(res.preemptions, want_pre)


@pytest.mark.parametrize("charge", ["none", "own", "queue"])
@pytest.mark.parametrize("n_slots", [1, 2])
def test_recompute_cost_matches_reference(charge, n_slots):
    arr, length, prompt = mixed_workload(5)
    rank = lambda j, age, setup: max(length[j] - age, 0) + setup
    want, want_pre = reference(arr, length, n_slots, rank, True, prompt=prompt, cost=1, charge=charge)
    res = bt.simulate(arr, length, bt.Remaining(length, charge=charge), n_slots=n_slots,
                      prompt_len=prompt, prefill_cost=1.0)
    np.testing.assert_allclose(res.completion, want)
    np.testing.assert_array_equal(res.preemptions, want_pre)
    assert want_pre.sum() > 0
    # every unit of slot time is either first-pass work or recomputation
    first_pass = float(np.sum(length + prompt))
    assert res.busy_time == pytest.approx(first_pass + res.recompute_time)
    assert res.recompute_time > 0


def test_no_preemption_means_no_recompute():
    arr, length, prompt = integer_workload(7)
    res = bt.simulate(arr, length, bt.Static(arr), n_slots=2, prompt_len=prompt, prefill_cost=0.5)
    assert res.recompute_time == 0
    assert np.all(res.completion >= arr + length + 0.5 * prompt - 1e-9)


# --------------------------------------------------------------------------------------
# Queueing formulas
# --------------------------------------------------------------------------------------
def erlang_c_wait(lam, mu, c):
    a = lam / mu
    rho = a / c
    top = a ** c / math.factorial(c) / (1 - rho)
    p_wait = top / (sum(a ** k / math.factorial(k) for k in range(c)) + top)
    return p_wait / (c * mu - lam)


def test_fcfs_several_slots_matches_erlang_c():
    rng = np.random.default_rng(1)
    n, c, mu, rho = 200_000, 4, 1.0, 0.8
    lam = rho * c * mu
    arr = np.cumsum(rng.exponential(1 / lam, n))
    service = rng.exponential(1 / mu, n)
    res = bt.simulate(arr, service, bt.Static(arr), n_slots=c)
    wait = (res.completion - arr - service)[n // 10:]
    assert wait.mean() == pytest.approx(erlang_c_wait(lam, mu, c), rel=0.05)


def _mm1_response(lam, kind, grid=200_000, top=40.0):
    """Mean response time of preemptive-shortest-job-first or SRPT for Exp(1) sizes."""
    x = np.linspace(0, top, grid + 1)[1:]
    dx = x[0]
    f = np.exp(-x)
    rho_x = lam * np.cumsum(x * f) * dx
    m2 = lam * np.cumsum(x * x * f) * dx
    if kind == "psjf":
        t_x = x / (1 - rho_x) + m2 / (2 * (1 - rho_x) ** 2)
    else:
        t_x = (m2 + lam * x * x * np.exp(-x)) / (2 * (1 - rho_x) ** 2) + np.cumsum(1 / (1 - rho_x)) * dx
    return float(np.sum(t_x * f) * dx)


@pytest.mark.parametrize("kind", ["psjf", "srpt"])
def test_preemptive_single_slot_matches_formula(kind):
    rng = np.random.default_rng(2)
    n, lam = 300_000, 0.7
    arr = np.cumsum(rng.exponential(1 / lam, n))
    size = rng.exponential(1.0, n)
    policy = bt.Static(size, preemptive=True) if kind == "psjf" else bt.Remaining(size)
    res = bt.simulate(arr, size, policy)
    got = (res.completion - arr)[n // 10:].mean()
    assert got == pytest.approx(_mm1_response(lam, kind), rel=0.03)


# --------------------------------------------------------------------------------------
# Gittins rank
# --------------------------------------------------------------------------------------
def brute_rank(p, x, age, setup=0.0):
    alive = [k for k in range(len(x)) if x[k] > age]
    tail = sum(p[k] for k in alive)
    best = math.inf
    for m in alive:
        hit = [k for k in alive if k <= m]
        prob = sum(p[k] for k in hit)
        if prob <= 0:
            continue
        spent = sum(p[k] * (x[k] - age) for k in hit) + (x[m] - age) * (tail - prob)
        best = min(best, (setup * tail + spent) / prob)
    return best


def test_gittins_point_mass_is_remaining_size():
    table = gt.GittinsTable(np.array([[0.0, 0.0, 1.0, 0.0]]), np.array([2.0, 4.0, 8.0, 16.0]), floor=0.0)
    assert table.rank(0, 0.0) == pytest.approx(8.0)
    assert table.rank(0, 5.0) == pytest.approx(3.0)
    assert table.rank(0, 5.0, setup=2.0) == pytest.approx(5.0)


def test_gittins_mean_left():
    table = gt.GittinsTable(np.array([[0.5, 0.25, 0.25]]), np.array([2.0, 4.0, 8.0]), floor=0.0)
    assert table.mean_left(0, 0.0) == pytest.approx(4.0)
    assert table.mean_left(0, 3.0) == pytest.approx(3.0)  # 4 or 8, equally likely
    assert table.mean_left(0, 8.0) == 0.0


def test_gittins_two_point_value():
    # half the jobs end at 1, half at 10: stopping at 1 costs 1 for a 1/2 chance
    table = gt.GittinsTable(np.array([[0.5, 0.5]]), np.array([1.0, 10.0]), floor=0.0)
    assert table.rank(0, 0.0) == pytest.approx(2.0)
    assert table.rank(0, 1.0) == pytest.approx(9.0)
    assert table.next_review(0, 0.0) == 1.0
    assert table.next_review(0, 1.0) == 10.0
    assert table.next_review(0, 10.0) == math.inf


def test_gittins_matches_brute_force():
    rng = np.random.default_rng(3)
    x = np.cumsum(rng.integers(1, 5, 12)).astype(float)
    probs = rng.dirichlet(np.full(12, 0.4), size=20)
    table = gt.GittinsTable(probs, x, floor=0.0)
    for i in range(20):
        for age in [0.0, 0.5, float(x[3]), float(x[6]) + 0.25, float(x[10])]:
            for setup in [0.0, 1.5]:
                assert table.rank(i, age, setup) == pytest.approx(brute_rank(probs[i], x, age, setup))


def test_gittins_survives_a_job_outside_its_prediction():
    table = gt.GittinsTable(np.array([[1.0, 0.0, 0.0]]), np.array([2.0, 4.0, 8.0]))
    assert math.isfinite(table.rank(0, 3.0))
    assert table.rank(0, 8.0) == 0.0 and table.next_review(0, 8.0) == math.inf


@pytest.mark.parametrize("n_slots", [1, 2])
def test_scaled_queue_charge_matches_reference(n_slots):
    arr, length, prompt = mixed_workload(8, load=0.9)
    rank = lambda j, age, setup: max(length[j] - age, 0) + setup
    want, want_pre = reference(arr, length, n_slots, rank, True, prompt=prompt, cost=1, charge="queue", scale=3)
    policy = bt.Remaining(length, charge="queue", charge_scale=3.0)
    res = bt.simulate(arr, length, policy, n_slots=n_slots, prompt_len=prompt, prefill_cost=1.0)
    np.testing.assert_allclose(res.completion, want)
    np.testing.assert_array_equal(res.preemptions, want_pre)
    plain = bt.simulate(arr, length, bt.Remaining(length, charge="queue"), n_slots=n_slots, prompt_len=prompt,
                        prefill_cost=1.0)
    assert 0 < res.preemptions.sum() < plain.preemptions.sum()


def test_queue_charge_preempts_less_when_the_queue_is_long():
    arr, length, prompt = mixed_workload(6, n=300)
    runs = {c: bt.simulate(arr, length, bt.Remaining(length, charge=c), prompt_len=prompt, prefill_cost=1.0)
            for c in ("none", "own", "queue")}
    assert runs["queue"].preemptions.sum() < runs["own"].preemptions.sum() < runs["none"].preemptions.sum()
    assert runs["queue"].recompute_time < runs["own"].recompute_time < runs["none"].recompute_time


@pytest.mark.parametrize("n_slots", [1, 2])
@pytest.mark.parametrize("cost,charge", [(0, "queue"), (1, "own"), (1, "queue")])
def test_gittins_schedule_matches_reference(n_slots, cost, charge):
    rng = np.random.default_rng(4)
    arr, length, prompt = mixed_workload(11, n=50)
    x = np.array([2.0, 8.0, 32.0, 128.0, 512.0])
    probs = rng.dirichlet(np.full(5, 0.6), size=7)
    which = rng.integers(0, 7, len(arr))
    table = gt.GittinsTable(probs, x, floor=0.0)
    # the table's own rank, so that requests with equal ranks tie the same way in both
    rank = lambda j, age, setup: table.rank(which[j], age, setup)
    commit = lambda j, age, setup: table.mean_left(which[j], age) + setup
    want, want_pre = reference(arr, length, n_slots, rank, True, prompt=prompt, cost=cost, charge=charge,
                               commit=commit)
    policy = bt.Gittins(table, which, charge=charge)
    res = bt.simulate(arr, length, policy, n_slots=n_slots, prompt_len=prompt, prefill_cost=float(cost))
    np.testing.assert_allclose(res.completion, want)
    np.testing.assert_array_equal(res.preemptions, want_pre)
    assert want_pre.sum() > 0


def test_bin_probabilities_from_other_heads():
    edges = np.geomspace(1.0, 2048.0, 64)
    g = gt.gaussian_bin_probs(np.array([300.0]), np.array([80.0]), edges)
    t = gt.logt_bin_probs(np.array([5.0]), np.array([0.6]), edges)
    for p in (g, t):
        assert p.shape == (1, 64) and np.all(p >= 0)
        assert p.sum() == pytest.approx(1.0)
    assert gt.support_points(edges).shape == (63,)
    merged = gt.merge_overflow(g)
    assert merged.shape == (1, 63) and merged.sum() == pytest.approx(1.0)
    assert merged[0, -1] == pytest.approx(g[0, -1] + g[0, -2])


def test_lognormal_bin_probabilities_follow_the_lognormal_cdf():
    from scipy.stats import lognorm

    edges = np.geomspace(1.0, 2048.0, 64)
    mu, sigma = np.array([5.0, 2.0, 9.0]), np.array([0.6, 1.2, 0.3])
    p = gt.lognormal_bin_probs(mu, sigma, edges)
    assert p.shape == (3, 64) and np.all(p >= 0) and p.sum(axis=1) == pytest.approx(1.0)
    for i in range(3):
        cdf = lognorm.cdf(edges, s=sigma[i], scale=np.exp(mu[i]))
        assert p[i, 5:63] == pytest.approx(np.diff(cdf)[5:], abs=1e-12)  # inner bins: the CDF between their edges
        assert p[i, 63] == pytest.approx(1 - cdf[-1], abs=1e-12)  # the last bin holds everything past the cap
        assert p[i, 0] == pytest.approx(cdf[1], abs=1e-12)  # and the first everything below its upper edge
    # log-spaced bins are equally wide in log length, so the fullest one holds the median exp(mu)
    assert p[2, 63] > 0.9 and p[0].argmax() == np.searchsorted(edges, np.exp(5.0), side="right") - 1


# --------------------------------------------------------------------------------------
# Fairness deadline
# --------------------------------------------------------------------------------------
def _starving_workload(gap, long=50.0):
    # one long job, then a steady stream of short jobs that takes the slot every time
    arr = np.array([0.0] + [0.5 + gap * i for i in range(400)])
    length = np.array([long] + [1.0] * 400)
    return arr, length


def test_deadline_rescues_a_starved_job():
    arr, length = _starving_workload(1.05)
    plain = bt.simulate(arr, length, bt.Remaining(length))
    deadline = arr + 3.0 * length
    fair = bt.simulate(arr, length, bt.Deadline(bt.Remaining(length), deadline, p90=length))
    assert plain.completion[0] > 400
    # it must start by the time its remaining work just fits, and is never preempted after
    assert fair.completion[0] <= deadline[0] + 1.0 + 1e-9
    assert fair.completion[0] < plain.completion[0]


def test_deadline_protection_ends_at_the_predicted_p90():
    arr, length = _starving_workload(1.05)
    deadline = arr + 3.0 * length
    trusted = bt.simulate(arr, length, bt.Deadline(bt.Remaining(length), deadline, p90=length))
    # the long request claims to need 10 units: once urgent it is protected for what is left of
    # those 10, then it is an ordinary request again and the short ones preempt it
    p90 = length.copy()
    p90[0] = 10.0
    res = bt.simulate(arr, length, bt.Deadline(bt.Remaining(length), deadline, p90=p90))
    assert trusted.preemptions[0] < res.preemptions[0]
    assert res.completion[0] > trusted.completion[0] + 100
    assert np.isfinite(res.completion).all()


def test_far_deadlines_change_nothing():
    arr, length, prompt = integer_workload(3)
    base = bt.simulate(arr, length, bt.Remaining(length), n_slots=2, prompt_len=prompt, prefill_cost=1.0)
    far = bt.Deadline(bt.Remaining(length), np.full(len(arr), 1e12), p90=length.astype(float))
    res = bt.simulate(arr, length, far, n_slots=2, prompt_len=prompt, prefill_cost=1.0)
    np.testing.assert_allclose(res.completion, base.completion)


# --------------------------------------------------------------------------------------
# Baselines from prior work
# --------------------------------------------------------------------------------------
def test_starvation_guard_promotes_a_waiting_job():
    arr, length = _starving_workload(1.0, long=12.0)  # the short jobs leave no gap
    score = length.copy()
    plain = bt.simulate(arr, length, bt.Static(score, preemptive=True))
    guard = bt.StarvationGuard(bt.Static(score, preemptive=True), starve_after=20.0, quantum=10.0)
    res = bt.simulate(arr, length, guard)
    assert plain.completion[0] > 400
    # runs 0.5, waits 20, is promoted for 10 units, waits 20 more, then needs 1.5 to finish
    assert res.completion[0] == pytest.approx(52.0)
    assert res.preemptions[0] == 2


def test_starvation_guard_with_no_trigger_changes_nothing():
    arr, length, _ = integer_workload(8)
    score = np.random.default_rng(0).random(len(arr))
    base = bt.simulate(arr, length, bt.Static(score, preemptive=True), n_slots=2)
    guard = bt.StarvationGuard(bt.Static(score, preemptive=True), starve_after=1e12, quantum=5.0)
    np.testing.assert_allclose(bt.simulate(arr, length, guard, n_slots=2).completion, base.completion)


@pytest.mark.parametrize("n_slots", [1, 2])
def test_tie_score_matches_direct_formula(n_slots):
    rng = np.random.default_rng(6)
    arr, length, _ = integer_workload(9, n=80, horizon=120)
    mean = rng.uniform(1, 12, len(arr))
    cvar = mean + rng.uniform(0, 20, len(arr))
    gamma, tau = 0.9, 7.0

    def pick(waiting, t, slots):
        beta = min(0.5, max(0.1, 0.1 * len(waiting) / slots))
        return min(waiting, key=lambda j: ((mean[j] + beta * cvar[j]) * gamma ** ((t - arr[j]) / tau), j))

    want, _ = reference(arr, length, n_slots, None, False, pick=pick)
    res = bt.simulate(arr, length, bt.TieScore(mean, cvar, arr, gamma=gamma, tau=tau), n_slots=n_slots)
    np.testing.assert_allclose(res.completion, want)


def test_tie_cvar_of_a_capped_log_t():
    mean, cvar = gt.logt_mean_cvar(np.array([5.0, 9.0]), np.array([0.5, 0.5]), cap=2048.0)
    assert np.all(cvar >= mean) and np.all(cvar <= 2048.0 + 1e-9)
    assert cvar[1] == pytest.approx(2048.0, rel=1e-3)
