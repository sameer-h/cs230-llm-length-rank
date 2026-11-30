"""Continuous-batching queue simulator with preemption and recompute cost.

The server decodes up to `n_slots` requests at once, one token per request per unit of time
(time is measured in decode steps). A request first pays its prefill, `prefill_cost` time
units per prompt token, then produces its response. A preempted request loses its cache:
when it is resumed it pays `prefill_cost` for its prompt and for every token it had already
produced before it produces the next one. With one slot, no preemption and no prefill this is
the single-server queue of lenrank.sim.simulator, and it reproduces that simulator exactly.

A policy gives every request a rank; lower runs first. Ranks must not rise while a request
runs, except at the ages the policy asks to be reviewed (`next_review`). A preemptive policy
lets the best waiting request (the challenger) take the slot of the worst running one when its
rank is lower. Preemption is not free, so the challenger's rank can be charged for the recompute
it would cause, by adding to its setup (`charge`):

    "none"   nothing
    "own"    the victim's recompute time
    "queue"  the victim's recompute time once per waiting request per slot, since the extra
             work delays every request that is waiting for a slot; `charge_scale` multiplies
             it (1 / (1 - load) also counts the requests that arrive before the queue drains)

With a charge, a second waiting request is also considered as challenger when the policy
defines `commit` (an ordering by expected work to completion): a large charge favours requests
that are sure to finish over requests with a small chance of finishing soon.

Two optional mechanisms sit on top:

* escalation: a waiting request becomes urgent at a time the policy chooses. Urgent requests
  run before all others, take the slot of the worst non-urgent request if no slot is free, and
  are not preempted until their urgency budget (slot time) is used up. `Deadline` uses this for
  the fairness deadline and `StarvationGuard` for the starvation counter of Fu et al. (2024).
* scan: a policy with a `pick` method chooses among the waiting requests each time a slot
  frees up (non-preemptive). `TieScore` uses this because its score depends on the queue.

The simulator ignores the slowdown that prefill causes for the other requests in the batch.
"""
from __future__ import annotations

import heapq
import math
from dataclasses import dataclass

import numpy as np

INF = math.inf
_FINISH, _REVIEW, _QUANTUM = 0, 1, 2


@dataclass
class SimResult:
    completion: np.ndarray  # completion time of each request
    preemptions: np.ndarray  # times each request was preempted
    busy_time: float  # slot time used, all requests
    recompute_time: float  # slot time spent redoing work lost to preemption


# --------------------------------------------------------------------------------------
# Policies
# --------------------------------------------------------------------------------------
CHARGES = ("none", "own", "queue")


class Policy:
    preemptive = False
    charge = "none"
    charge_scale = 1.0
    escalates = False
    commit = None
    pick = None

    def rank(self, j: int, age: float, setup: float) -> float:
        raise NotImplementedError

    def next_review(self, j: int, age: float) -> float:
        return INF

    def escalation(self, j: int, age: float, setup: float, since: float) -> float:
        """Time at which request j becomes urgent, given it has been waiting since `since`."""
        return INF

    def running_escalation(self, j: int, age: float, setup: float) -> float:
        return INF

    def urgent_key(self, j: int) -> float:
        return 0.0

    def urgent_budget(self, j: int, age: float, setup: float) -> float:
        """Slot time an escalated request stays urgent."""
        return INF


class Static(Policy):
    """Fixed key per request: arrival time for first-come-first-served, a predicted length for
    shortest-first. With preemptive=True a waiting request with a lower key takes a slot."""

    def __init__(self, key, preemptive: bool = False):
        self.key = np.asarray(key, dtype=np.float64).reshape(-1).tolist()
        self.preemptive = preemptive

    def rank(self, j, age, setup):
        return self.key[j]


class Remaining(Policy):
    """Preemptive, ranked by size minus tokens produced. The true lengths give shortest
    remaining processing time; a point prediction gives its plug-in version."""

    preemptive = True

    def __init__(self, size, charge: str = "none", charge_scale: float = 1.0):
        if charge not in CHARGES:
            raise ValueError(f"charge must be one of {CHARGES}")
        self.size = np.asarray(size, dtype=np.float64).reshape(-1).tolist()
        self.charge, self.charge_scale = charge, float(charge_scale)

    def rank(self, j, age, setup):
        left = self.size[j] - age
        return (left if left > 0 else 0.0) + setup


class Gittins(Policy):
    """Preemptive, ranked by the Gittins index of the predicted distribution (lenrank.sim.gittins).
    index[j] is the row of the table that holds request j's prediction."""

    preemptive = True

    def __init__(self, table, index, charge: str = "queue", charge_scale: float = 1.0):
        if charge not in CHARGES:
            raise ValueError(f"charge must be one of {CHARGES}")
        self.table = table
        self.index = np.asarray(index, dtype=np.int64).reshape(-1).tolist()
        self.charge, self.charge_scale = charge, float(charge_scale)

    def rank(self, j, age, setup):
        return self.table.rank(self.index[j], age, setup)

    def commit(self, j, age, setup):
        return self.table.mean_left(self.index[j], age) + setup

    def next_review(self, j, age):
        return self.table.next_review(self.index[j], age)


class Deadline(Policy):
    """Adds a completion deadline to a preemptive policy. A request becomes urgent when its
    predicted remaining work (setup plus what is left of its predicted 90th percentile) no
    longer fits before its deadline; urgent requests run earliest deadline first. The protection
    covers that predicted work only: a request that runs past its predicted 90th percentile is an
    ordinary request again and is never urgent a second time."""

    escalates = True

    def __init__(self, base: Policy, deadline, p90):
        self.base = base
        self.preemptive = base.preemptive
        self.charge, self.charge_scale = base.charge, base.charge_scale
        self.commit = base.commit
        self.deadline = np.asarray(deadline, dtype=np.float64).reshape(-1).tolist()
        self.p90 = np.asarray(p90, dtype=np.float64).reshape(-1).tolist()
        self.rank = base.rank
        self.next_review = base.next_review

    def escalation(self, j, age, setup, since):
        left = self.p90[j] - age
        return self.deadline[j] - setup - left if left > 1e-6 else INF

    def running_escalation(self, j, age, setup):
        return self.escalation(j, age, setup, 0.0)

    def urgent_key(self, j):
        return self.deadline[j]

    def urgent_budget(self, j, age, setup):
        return setup + max(self.p90[j] - age, 0.0)


class StarvationGuard(Policy):
    """Starvation counter of Fu et al. (2024): a request that waits `starve_after` time units
    without being scheduled is promoted above all others and keeps that priority for `quantum`
    units of slot time. Promoted requests are ordered by the base policy's rank."""

    escalates = True

    def __init__(self, base: Policy, starve_after: float, quantum: float):
        self.base = base
        self.preemptive = base.preemptive
        self.charge, self.charge_scale = base.charge, base.charge_scale
        self.commit = base.commit
        self.starve_after = float(starve_after)
        self.quantum = float(quantum)
        self.rank = base.rank
        self.next_review = base.next_review

    def escalation(self, j, age, setup, since):
        return since + self.starve_after

    def urgent_key(self, j):
        return self.base.rank(j, 0.0, 0.0)

    def urgent_budget(self, j, age, setup):
        return self.quantum


class TieScore(Policy):
    """Scheduler of Zheng et al. (2026), non-preemptive. The score of a waiting request is
    (mean + beta * cvar) * gamma ** (waited / tau) with beta = clip(0.1 * queue / slots, 0.1, 0.5);
    the lowest score runs next."""

    def __init__(self, mean, cvar, arrivals, gamma: float = 0.9, tau: float = 30.0):
        self.mean = np.asarray(mean, dtype=np.float64).reshape(-1)
        self.cvar = np.asarray(cvar, dtype=np.float64).reshape(-1)
        self.arrivals = np.asarray(arrivals, dtype=np.float64).reshape(-1)
        self.decay = math.log(gamma) / float(tau)

    def rank(self, j, age, setup):
        return 0.0

    def pick(self, waiting, now, n_slots):
        ids = np.asarray(waiting)
        beta = min(0.5, max(0.1, 0.1 * len(waiting) / n_slots))
        score = np.log(self.mean[ids] + beta * self.cvar[ids]) + (now - self.arrivals[ids]) * self.decay
        return waiting[int(np.argmin(score))]


# --------------------------------------------------------------------------------------
# Engine
# --------------------------------------------------------------------------------------
def simulate(arrivals, lengths, policy: Policy, n_slots: int = 1, prompt_len=None,
             prefill_cost: float = 0.0) -> SimResult:
    """Run every request to completion and return completion times aligned with the inputs."""
    a = np.asarray(arrivals, dtype=np.float64).reshape(-1)
    n = a.size
    length = np.asarray(lengths, dtype=np.float64).reshape(-1).tolist()
    prompt = (np.zeros(n) if prompt_len is None else np.asarray(prompt_len, dtype=np.float64).reshape(-1))
    if len(length) != n or prompt.size != n:
        raise ValueError("arrivals, lengths and prompt_len must have the same length")
    if n_slots < 1 or prefill_cost < 0 or min(length, default=0.0) < 0:
        raise ValueError("need n_slots >= 1 and non-negative lengths and prefill cost")
    cost = float(prefill_cost)
    first_setup = float(np.sum(cost * prompt))
    prompt = prompt.tolist()
    order = np.argsort(a, kind="stable").tolist()
    arr = a.tolist()

    age = [0.0] * n
    setup = [cost * p for p in prompt]
    urgent = [False] * n
    budget = [INF] * n
    version = [0] * n
    since = [0.0] * n  # last time a running request's state was brought up to date
    bound = [INF] * n  # upper bound on a running request's current rank
    ev_time, ev_kind, ev_age = [INF] * n, [0] * n, [0.0] * n
    completion = np.full(n, np.nan)
    preemptions = np.zeros(n, dtype=np.int64)
    normal, committed, hurry, timers, running, listed = [], [], [], [], [], []
    second = policy.commit is not None and policy.charge != "none" and cost > 0
    scan = policy.pick is not None
    state = {"seq": 0, "waiting": 0, "busy": 0.0, "setup": 0.0}
    rank, next_review = policy.rank, policy.next_review

    def enqueue(j, now):
        version[j] += 1
        state["seq"] += 1
        state["waiting"] += 1
        if scan:
            listed.append(j)
            return
        when = policy.escalation(j, age[j], setup[j], now) if policy.escalates else INF
        if when <= now:
            urgent[j] = True
            budget[j] = policy.urgent_budget(j, age[j], setup[j])
        if urgent[j]:
            heapq.heappush(hurry, (policy.urgent_key(j), state["seq"], j, version[j]))
            return
        heapq.heappush(normal, (rank(j, age[j], setup[j]), state["seq"], j, version[j]))
        if second:
            heapq.heappush(committed, (policy.commit(j, age[j], setup[j]), state["seq"], j, version[j]))
        if when < INF:
            heapq.heappush(timers, (when, state["seq"], j, version[j]))

    def top(heap):
        while heap and heap[0][3] != version[heap[0][2]]:
            heapq.heappop(heap)
        return heap[0] if heap else None

    def plan(j):
        """Next thing that happens to running request j if it is left alone."""
        base = since[j] + setup[j]
        when, kind = base + (length[j] - age[j]), _FINISH
        review = next_review(j, age[j])
        if review < length[j] and base + (review - age[j]) < when:
            when, kind = base + (review - age[j]), _REVIEW
            ev_age[j] = review
        if urgent[j] and since[j] + budget[j] < when:
            when, kind = since[j] + budget[j], _QUANTUM
        ev_time[j], ev_kind[j] = when, kind
        bound[j] = rank(j, age[j], setup[j])

    def sync(j, now):
        dt = now - since[j]
        if dt <= 0:
            return
        state["busy"] += dt
        if dt < setup[j]:
            setup[j] -= dt
            state["setup"] += dt
        else:
            state["setup"] += setup[j]
            age[j] += dt - setup[j]
            setup[j] = 0.0
        if budget[j] < INF:
            budget[j] -= dt
        since[j] = now

    def start(j, now):
        version[j] += 1  # drops its queue and timer entries
        state["waiting"] -= 1
        running.append(j)
        since[j] = now
        plan(j)

    def dispatch(now):
        while len(running) < n_slots and state["waiting"]:
            if scan:
                j = policy.pick(listed, now, n_slots)
                listed.remove(j)
            else:
                entry = top(hurry) or top(normal)
                j = entry[2]
            start(j, now)
        if scan or not (policy.preemptive or policy.escalates):
            return
        while True:
            entry, hurried = top(hurry), True
            if entry is None:
                entry, hurried = (top(normal) if policy.preemptive else None), False
                if entry is None:
                    return
                if entry[0] >= max((bound[j] for j in running if not urgent[j]), default=-INF):
                    return
            victim, worst = -1, -INF
            for j in running:
                if urgent[j]:
                    continue
                sync(j, now)
                if policy.escalates and now >= policy.running_escalation(j, age[j], setup[j]):
                    urgent[j] = True
                    budget[j] = policy.urgent_budget(j, age[j], setup[j])
                    plan(j)
                    continue
                r = bound[j] = rank(j, age[j], setup[j])
                if r > worst or (r == worst and j > victim):
                    victim, worst = j, r
            if victim < 0:
                return
            i = entry[2]
            if not hurried:
                mine = entry[0]
                if not mine < worst:
                    return
                extra = cost * (prompt[victim] + age[victim])
                if policy.charge == "queue":
                    extra *= policy.charge_scale * state["waiting"] / n_slots
                if policy.charge != "none" and extra > 0:
                    mine = rank(i, age[i], setup[i] + extra)
                    other = top(committed) if second else None
                    if other is not None and other[2] != i:
                        theirs = rank(other[2], age[other[2]], setup[other[2]] + extra)
                        if theirs < mine:
                            i, mine = other[2], theirs
                    if not mine < worst:
                        return
            running.remove(victim)
            setup[victim] = cost * (prompt[victim] + age[victim])
            preemptions[victim] += 1
            enqueue(victim, now)
            start(i, now)

    nxt = 0
    while nxt < n or running or state["waiting"]:
        now = arr[order[nxt]] if nxt < n else INF
        for j in running:
            if ev_time[j] < now:
                now = ev_time[j]
        timer = top(timers)
        if timer is not None and timer[0] < now:
            now = timer[0]
        for j in [j for j in running if ev_time[j] <= now]:
            sync(j, now)
            kind = ev_kind[j]
            if kind == _FINISH:
                completion[j] = now
                running.remove(j)
                continue
            if kind == _REVIEW:
                age[j], setup[j] = ev_age[j], 0.0
            else:
                urgent[j], budget[j] = False, INF
            plan(j)
        while timer is not None and timer[0] <= now:
            heapq.heappop(timers)
            j = timer[2]
            urgent[j], budget[j] = True, policy.urgent_budget(j, age[j], setup[j])
            version[j] += 1
            state["seq"] += 1
            heapq.heappush(hurry, (policy.urgent_key(j), state["seq"], j, version[j]))
            timer = top(timers)
        while nxt < n and arr[order[nxt]] <= now:
            enqueue(order[nxt], now)
            nxt += 1
        dispatch(now)

    return SimResult(completion, preemptions, state["busy"], state["setup"] - first_setup)
