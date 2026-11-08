"""Single-server queue simulation for length-aware request scheduling.

Model: requests arrive over time and are served one at a time by a single server (one LLM
replica decoding one request at a time). Service is non-preemptive: once a request starts
it runs to completion. Whenever the server becomes free it starts the waiting request with
the smallest priority value, breaking ties by earlier arrival. FCFS is priority = arrival
time; the oracle shortest-job-first (SJF) policy is priority = true length; a learned
scheduler uses priority = predicted score (lower score = shorter predicted response).

The simulator is validated against two classical M/G/1 results (see tests):

- FCFS mean wait, Pollaczek-Khinchine formula: W = lambda E[S^2] / (2 (1 - rho)).
- Non-preemptive priority by job size (SJF), Cobham (1954) / Phipps (1956), see also
  Conway, Maxwell and Miller (1967): a job of size x waits on average
  W(x) = lambda E[S^2] / (2 (1 - rho(x-)) (1 - rho(x))), with rho(x) = lambda E[S 1{S <= x}]
  and rho(x-) = lambda E[S 1{S < x}].

References
----------
- F. Pollaczek (1930). Uber eine Aufgabe der Wahrscheinlichkeitstheorie. Math. Z. 32.
- A. Y. Khinchine (1932). Mathematical theory of a stationary queue. Mat. Sbornik 39(4).
- A. Cobham (1954). Priority assignment in waiting line problems. Operations Research 2(1):70-76.
- T. E. Phipps (1956). Machine repair as a priority waiting-line problem. Operations Research
  4(1):76-85.
- R. W. Conway, W. L. Maxwell and L. W. Miller (1967). Theory of Scheduling. Addison-Wesley.
- L. Kleinrock (1975, 1976). Queueing Systems, Vols. 1 and 2. Wiley.
- M. Harchol-Balter (2013). Performance Modeling and Design of Computer Systems, Ch. 23 and 31.
  Cambridge University Press.
- B. Efron and R. J. Tibshirani (1993). An Introduction to the Bootstrap. Chapman & Hall.
"""
from __future__ import annotations

import heapq
import math
from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

__all__ = ["simulate_queue", "run_experiment", "paired_bootstrap_ci"]

RESULT_COLUMNS = [
    "method",
    "load",
    "seed",
    "mean_latency",
    "p50_latency",
    "p90_latency",
    "p99_latency",
    "mean_wait",
    "mean_norm_latency",
]
BUILTIN_METHODS = ("fcfs", "oracle")


# --------------------------------------------------------------------------------------
# Core simulator
# --------------------------------------------------------------------------------------
def _priority_keys(priority_in_arrival_order: np.ndarray) -> tuple[list[int], list[int]]:
    """Map priorities to a total order of integer heap keys.

    Requests are indexed by arrival order. ``by_key[r]`` is the request with the r-th
    smallest (priority, arrival index) and ``key[k]`` is the rank of request k, so a heap
    of plain ints (cheaper to compare than tuples) pops the right request. The stable sort
    implements the tie break by earlier arrival.
    """
    n = priority_in_arrival_order.size
    by_key = np.argsort(priority_in_arrival_order, kind="stable")
    key = np.empty(n, dtype=np.int64)
    key[by_key] = np.arange(n, dtype=np.int64)
    return key.tolist(), by_key.tolist()


def _event_loop(a: list[float], s: list[float], key: list[int], by_key: list[int]) -> list[float]:
    """Run the non-preemptive priority queue; all inputs are indexed in arrival order.

    ``a`` must be sorted ascending. Requests that arrive exactly when the server frees up
    are eligible for that decision. Plain Python lists keep per-event overhead low.
    """
    n = len(a)
    a = a + [math.inf]  # sentinel so the admission loop needs no bounds check
    heap: list[int] = []
    push, pop = heapq.heappush, heapq.heappop
    completion = [0.0] * n
    t = -math.inf
    i = 0
    for _ in range(n):
        # Nothing admitted yet; if the next request arrives after the server frees up,
        # the server idles until that arrival.
        if not heap and a[i] > t:
            t = a[i]
        while a[i] <= t:
            push(heap, key[i])
            i += 1
        k = by_key[pop(heap)]
        t += s[k]
        completion[k] = t
    return completion


def _as_1d(x, name: str) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be 1-D")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be finite")
    return arr


def simulate_queue(arrivals, service, priority) -> np.ndarray:
    """Simulate a single-server, non-preemptive priority queue.

    Parameters
    ----------
    arrivals : (n,) arrival times (any order).
    service : (n,) non-negative service times.
    priority : (n,) priority values; the server always starts the waiting request with the
        smallest value. Ties go to the earlier arrival, and exact ties in arrival time go to
        the lower input index. ``priority = arrivals`` gives FCFS.

    Returns
    -------
    (n,) completion times, aligned with the inputs. Latency is ``completion - arrivals``
    and waiting time is ``completion - arrivals - service``.

    A heap-based event loop: O(n log n) time and one push and one pop per request.
    """
    a = _as_1d(arrivals, "arrivals")
    s = _as_1d(service, "service")
    p = _as_1d(priority, "priority")
    if not (a.shape == s.shape == p.shape):
        raise ValueError("arrivals, service and priority must have the same shape")
    if np.any(s < 0):
        raise ValueError("service times must be non-negative")
    n = a.size
    if n == 0:
        return np.empty(0, dtype=np.float64)
    order = np.argsort(a, kind="stable")
    key, by_key = _priority_keys(p[order])
    comp_sorted = _event_loop(a[order].tolist(), s[order].tolist(), key, by_key)
    completion = np.empty(n, dtype=np.float64)
    completion[order] = comp_sorted
    return completion


# --------------------------------------------------------------------------------------
# Experiment driver
# --------------------------------------------------------------------------------------
def _latency_stats(completion: np.ndarray, arrivals: np.ndarray, service: np.ndarray) -> dict:
    latency = completion - arrivals
    p50, p90, p99 = np.percentile(latency, [50, 90, 99])
    return {
        "mean_latency": float(latency.mean()),
        "p50_latency": float(p50),
        "p90_latency": float(p90),
        "p99_latency": float(p99),
        "mean_wait": float((latency - service).mean()),
        "mean_norm_latency": float((latency / service).mean()),
    }


def run_experiment(
    lengths,
    scores_by_method: Mapping[str, np.ndarray],
    loads: Sequence[float],
    n_requests: int = 20000,
    n_seeds: int = 20,
    seed: int = 0,
    time_per_token: float = 1.0,
) -> pd.DataFrame:
    """Compare schedulers on simulated open-loop traffic built from a pool of test items.

    For each replicate r in range(n_seeds) and each load rho:
      * draw ``n_requests`` item indices with replacement from the pool;
      * service = lengths[idx] * time_per_token;
      * Poisson arrivals with rate lambda = rho / mean(service over the whole pool), so rho
        is the nominal server utilization (it fluctuates slightly with the sample);
      * simulate every method: "fcfs" (priority = arrival time), "oracle" (priority = true
        length) and each entry of ``scores_by_method`` (priority = score[idx]).

    Common random numbers: within a replicate all methods see the identical request
    sample and arrival times, so method differences are paired. The replicate's indices and
    unit-rate inter-arrival draws are also shared across loads (arrival times are rescaled
    by 1 / lambda), which makes curves over load smoother without affecting per-load
    comparisons. Replicates are independent streams spawned from ``seed``.

    All requests are counted (no warm-up deletion); the system starts empty and drains
    after the last arrival, identically for every method.

    Returns
    -------
    DataFrame with one row per (method, load, seed) and columns method, load, seed,
    mean_latency, p50_latency, p90_latency, p99_latency, mean_wait, mean_norm_latency
    (mean of latency / service). ``seed`` is the replicate index 0..n_seeds-1.
    """
    L = _as_1d(lengths, "lengths")
    if L.size == 0:
        raise ValueError("lengths is empty")
    if np.any(L <= 0):
        raise ValueError("lengths must be positive (normalized latency divides by service)")
    if time_per_token <= 0:
        raise ValueError("time_per_token must be positive")
    loads = [float(x) for x in loads]
    if any(x <= 0 for x in loads):
        raise ValueError("loads must be positive")
    scores: dict[str, np.ndarray] = {}
    for name, v in scores_by_method.items():
        if name in BUILTIN_METHODS:
            raise ValueError(f"method name {name!r} is reserved for the built-in baseline")
        arr = _as_1d(v, f"scores_by_method[{name!r}]")
        if arr.shape != L.shape:
            raise ValueError(f"scores for {name!r} have shape {arr.shape}, expected {L.shape}")
        scores[name] = arr

    mean_service = float(L.mean()) * time_per_token
    rows: list[dict] = []
    for rep, child in enumerate(np.random.SeedSequence(seed).spawn(n_seeds)):
        rng = np.random.default_rng(child)
        idx = rng.integers(0, L.size, size=n_requests)
        unit_arrivals = np.cumsum(rng.standard_exponential(n_requests))  # rate-1 Poisson
        service = L[idx] * time_per_token
        service_list = service.tolist()

        # Arrivals are already sorted and every priority except FCFS is load-independent,
        # so the heap keys are computed once per replicate and reused across loads.
        fcfs_keys = list(range(n_requests))
        method_keys = {"fcfs": (fcfs_keys, fcfs_keys), "oracle": _priority_keys(service)}
        for name, sc in scores.items():
            method_keys[name] = _priority_keys(sc[idx])

        for load in loads:
            arrivals = unit_arrivals * (mean_service / load)
            arrival_list = arrivals.tolist()
            for method, (key, by_key) in method_keys.items():
                comp = np.asarray(_event_loop(arrival_list, service_list, key, by_key))
                rows.append(
                    {"method": method, "load": load, "seed": rep,
                     **_latency_stats(comp, arrivals, service)}
                )

    df = pd.DataFrame(rows, columns=RESULT_COLUMNS)
    return df.sort_values(["load", "seed"], kind="stable").reset_index(drop=True)


# --------------------------------------------------------------------------------------
# Paired bootstrap over replicates
# --------------------------------------------------------------------------------------
def paired_bootstrap_ci(
    df: pd.DataFrame,
    method_a: str,
    method_b: str,
    load: float,
    metric: str = "mean_latency",
    n_boot: int = 10000,
    alpha: float = 0.05,
    seed: int = 0,
) -> dict:
    """Percentile bootstrap CI for the mean paired difference metric(a) - metric(b).

    Rows of ``df`` (as returned by :func:`run_experiment`) at the given load are paired by
    ``seed``; replicates are resampled with replacement (Efron and Tibshirani 1993). Because
    both methods share each replicate's requests and arrivals, pairing removes most of the
    between-replicate variance.

    Returns
    -------
    dict with mean_diff (mean of a - b), lo and hi (CI for mean_diff), rel_diff
    (mean_diff / mean of b), rel_lo and rel_hi (CI for the relative difference, computed
    as a ratio of resampled means), and n_seeds (number of paired replicates).
    """
    loads = df["load"].to_numpy(dtype=np.float64)
    sub = df[np.isclose(loads, float(load), rtol=1e-9, atol=1e-12)]

    def column(method: str) -> pd.Series:
        rows = sub[sub["method"] == method]
        if rows.empty:
            raise ValueError(f"no rows for method {method!r} at load {load}")
        if rows["seed"].duplicated().any():
            raise ValueError(f"duplicate seeds for method {method!r} at load {load}")
        return rows.set_index("seed")[metric]

    paired = pd.concat([column(method_a), column(method_b)], axis=1, join="inner",
                       keys=["a", "b"]).dropna().sort_index()  # row order must not matter
    m = len(paired)
    if m < 2:
        raise ValueError(f"need at least 2 paired seeds, found {m}")
    a = paired["a"].to_numpy(dtype=np.float64)
    b = paired["b"].to_numpy(dtype=np.float64)
    diff = a - b

    rng = np.random.default_rng(seed)
    resample = rng.integers(0, m, size=(n_boot, m))
    boot_diff = diff[resample].mean(axis=1)
    boot_rel = boot_diff / b[resample].mean(axis=1)
    q = [alpha / 2, 1 - alpha / 2]
    lo, hi = np.quantile(boot_diff, q)
    rel_lo, rel_hi = np.quantile(boot_rel, q)
    mean_diff = float(diff.mean())
    return {
        "mean_diff": mean_diff,
        "lo": float(lo),
        "hi": float(hi),
        "rel_diff": mean_diff / float(b.mean()),
        "rel_lo": float(rel_lo),
        "rel_hi": float(rel_hi),
        "n_seeds": int(m),
    }
