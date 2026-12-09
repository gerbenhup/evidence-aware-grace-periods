"""Numba kernels: alarm policies fused with the objective bookkeeping.

One call of `simulate_record` runs a policy state machine (FDGP or EAGP) over one record for
one replication and counts, online: true positives, false negatives, false alarms,
monitored time and the EMS response time. There are no per-step alarm arrays and no Python
dispatch per replication. Records with an event end at the detection-window end (see
detection.py), so no alarm can start after the window.

Random user-response delays come from a counter-based generator (SplitMix64 finaliser on
(stream key, replication, record key, draw index)): every draw is an independent function
of its coordinates, so results do not depend on thread count, evaluation order or
batching.

Time convention: an alarm is dated at the start of the step in which it is raised. It counts as a
detection when that time lies in [onset + alarm_margin[0], onset + alarm_margin[1]], and the
EMS-alert time is measured to the same point: (first EMS step - onset) * dt, in [-10, 90] s.

Filter: the prior odds of the first step are the stationary odds O* = pi / r (`prior0`); every later
step propagates the posterior odds through the two-state chain (`_predict`) and multiplies by the
step's evidence (sensor dLLR, see detection.py; wearer response or silence for EAGP).

Stats vector layout (float64[N_STATS]):
    0 LA_TP  1 LA_FN  2 LA_FP  3 EMSA_TP  4 EMSA_FN  5 EMSA_FP
    6 monitored time  7 sum of EMS response times  8 number of EMS response times
    9 number of random draws consumed
"""
from __future__ import annotations

import math

import numpy as np
from numba import njit, prange

N_STATS = 10
N_OUT = 9
FDGP = 0
EAGP = 1

INF = 1e18
_GOLDEN = np.uint64(0x9E3779B97F4A7C15)
_M1 = np.uint64(0xBF58476D1CE4E5B9)
_M2 = np.uint64(0x94D049BB133111EB)
_S30 = np.uint64(30)
_S27 = np.uint64(27)
_S31 = np.uint64(31)
_S11 = np.uint64(11)
_TWO_M53 = 1.0 / 9007199254740992.0


# ---------------------------------------------------------------------------
# Counter-based random numbers
# ---------------------------------------------------------------------------

@njit(inline='always', cache=True)
def _mix64(z):
    z = (z ^ (z >> _S30)) * _M1
    z = (z ^ (z >> _S27)) * _M2
    return z ^ (z >> _S31)


@njit(cache=True)
def stream_state(key, rep, rec_key):
    """Per-(replication, record) generator state."""
    h = _mix64(key + np.uint64(rep + 1) * _GOLDEN)
    return _mix64(h + (rec_key + np.uint64(1)) * _GOLDEN)


@njit(inline='always', cache=True)
def _uniform(state, n):
    z = _mix64(state + np.uint64(n + 1) * _GOLDEN)
    return (float(z >> _S11) + 0.5) * _TWO_M53


@njit(inline='always', cache=True)
def _interp(u, xs, ys):
    """Linear interpolation with constant extrapolation (scipy interp1d, fill=(ys[0], ys[-1]))."""
    n = xs.shape[0]
    if u <= xs[0]:
        return ys[0]
    if u >= xs[n - 1]:
        return ys[n - 1]
    lo = 0
    hi = n - 1
    while hi - lo > 1:  # invariant: xs[lo] <= u < xs[hi]
        mid = (lo + hi) // 2
        if xs[mid] <= u:
            lo = mid
        else:
            hi = mid
    i = lo
    x0 = xs[i]
    x1 = xs[i + 1]
    return ys[i] + (ys[i + 1] - ys[i]) * (u - x0) / (x1 - x0)


@njit(inline='always', cache=True)
def _draw(n_draws, state, icdf_x, icdf_y):
    """User-response delay in seconds (inverse-CDF sample)."""
    return _interp(_uniform(state, n_draws), icdf_x, icdf_y)


# ---------------------------------------------------------------------------
# Thresholds
# ---------------------------------------------------------------------------

@njit(inline='always', cache=True)
def _scale(lower, x, log_upper):
    """Map x in [0, 1] log-linearly onto [lower, upper]."""
    a = math.log(lower)
    return math.exp(a + x * (log_upper - a))


@njit(cache=True)
def fdgp_threshold(params, bounds):
    return _scale(bounds[1], params[1], math.log(bounds[2]))


@njit(cache=True)
def eagp_thresholds(params, bounds):
    """(tau_LA_down, tau_LA_up, tau_EMS_down, tau_EMS_up); each threshold is mapped onto the range
    above the one it must exceed."""
    log_ub = math.log(bounds[2])
    la_lower = _scale(bounds[0], params[1], log_ub)
    la_upper = _scale(max(la_lower, bounds[1]), params[2], log_ub)
    ems_lower = _scale(max(la_lower, bounds[0]), params[3], log_ub)
    ems_upper = _scale(max(la_upper, ems_lower), params[4], log_ub)
    return la_lower, la_upper, ems_lower, ems_upper


@njit(inline='always', cache=True)
def _predict(posterior, sm00, sm01, sm10, sm11):
    """Prior odds of OHCA at the next step: the posterior odds propagated through the two-state chain."""
    return (sm01 + sm11 * posterior) / (sm00 + sm10 * posterior)


# ---------------------------------------------------------------------------
# Online objective bookkeeping
# ---------------------------------------------------------------------------

@njit(inline='always', cache=True)
def _classify(s, has_event, lo, hi):
    """0: before the window (false alarm), 1: inside the window, 2: after the window
    (cannot occur: records with an event end at the window end)."""
    if not has_event:
        return 0
    if lo <= s and s <= hi:
        return 1
    if s < lo:
        return 0
    return 2


@njit(inline='always', cache=True)
def _finalize(out, has_event, onset, n_steps, dt,
              la_before, la_in, ems_before, ems_in, ems_first):
    if has_event:
        la_tp = la_in > 0
        if la_tp:
            out[0] = 1.0
            out[1] = 0.0
            out[2] = la_before
        else:
            out[0] = 0.0
            out[1] = 1.0
            out[2] = la_before
        if ems_in > 0 and la_tp:
            out[3] = 1.0
            out[4] = 0.0
            out[5] = ems_before
            out[7] = (ems_first - onset) * dt
            out[8] = 1.0
        else:
            out[3] = 0.0
            out[4] = 1.0
            out[5] = ems_before + ems_in
            out[7] = 0.0
            out[8] = 0.0
        out[6] = onset * dt
    else:
        out[0] = 0.0
        out[1] = 0.0
        out[2] = la_before
        out[3] = 0.0
        out[4] = 0.0
        out[5] = ems_before
        out[6] = n_steps * dt
        out[7] = 0.0
        out[8] = 0.0


# ---------------------------------------------------------------------------
# Policies
# ---------------------------------------------------------------------------

@njit(cache=True)
def _run_fdgp(out, params, lrd, ann, onset, prior0, sm, dt, bounds, m0, m1,
              state_key, icdf_x, icdf_y):
    UILLR = params[0]
    grace_period = params[2]
    threshold = fdgp_threshold(params, bounds)
    UILLR_exp = math.exp(UILLR)
    sm00 = sm[0, 0]
    sm01 = sm[0, 1]
    sm10 = sm[1, 0]
    sm11 = sm[1, 1]

    n = lrd.shape[0]
    has_event = onset >= 0.0
    lo = onset + m0 / dt
    hi = onset + m1 / dt

    state = 0
    posterior = 0.0
    expiry = 0.0
    urs = 0.0
    n_draws = 0
    local_prev = False
    ems_prev = False
    la_before = 0.0
    la_in = 0.0
    ems_before = 0.0
    ems_in = 0.0
    ems_first = -1.0

    for step in range(n):
        local = False
        ems = False
        if state == 0 or state == 1:
            if state == 0:
                prior = prior0
            else:
                prior = _predict(posterior, sm00, sm01, sm10, sm11)
            posterior = prior * lrd[step]
            if posterior > threshold:
                local = True
                state = 2
                expiry = step + grace_period / dt
                if ann[step]:
                    urs = INF
                else:
                    tau = _draw(n_draws, state_key, icdf_x, icdf_y)
                    urs = step + tau / dt
                    n_draws += 1
            else:
                state = 1
        elif state == 2:
            if ann[step]:
                urs = INF
            prior = _predict(posterior, sm00, sm01, sm10, sm11)
            if step >= urs:
                posterior = prior * lrd[step] * UILLR_exp
                state = 1
            elif step >= expiry:
                posterior = prior * lrd[step]
                local = True
                ems = True
                state = 3
            else:
                posterior = prior * lrd[step]
                local = True
        else:
            if ann[step]:
                urs = INF
            prior = _predict(posterior, sm00, sm01, sm10, sm11)
            if step >= urs:
                posterior = prior * lrd[step] * UILLR_exp
                state = 1
            else:
                posterior = prior * lrd[step]
                local = True
                ems = True

        if local and not local_prev:
            c = _classify(step, has_event, lo, hi)
            if c == 0:
                la_before += 1.0
            elif c == 1:
                la_in += 1.0
        if ems and not ems_prev:
            c = _classify(step, has_event, lo, hi)
            if c == 0:
                ems_before += 1.0
            elif c == 1:
                if ems_first < 0.0:
                    ems_first = float(step)
                ems_in += 1.0
        local_prev = local
        ems_prev = ems

    _finalize(out, has_event, onset, n, dt, la_before, la_in, ems_before, ems_in, ems_first)
    out[9] = n_draws


@njit(cache=True)
def _run_eagp(out, params, lrd, ann, onset, prior0, sm, dt, bounds, m0, m1,
              state_key, icdf_x, icdf_y, sf_table):
    UILLR = params[0]
    la_lower, la_upper, ems_lower, ems_upper = eagp_thresholds(params, bounds)
    UILLR_exp = math.exp(UILLR)
    sm00 = sm[0, 0]
    sm01 = sm[0, 1]
    sm10 = sm[1, 0]
    sm11 = sm[1, 1]
    n_sf = sf_table.shape[0]

    n = lrd.shape[0]
    has_event = onset >= 0.0
    lo = onset + m0 / dt
    hi = onset + m1 / dt

    state = 0
    posterior = 0.0
    urs = 0.0
    alarm_start = 0
    n_draws = 0
    local_prev = False
    ems_prev = False
    la_before = 0.0
    la_in = 0.0
    ems_before = 0.0
    ems_in = 0.0
    ems_first = -1.0

    for step in range(n):
        local = False
        ems = False
        if state == 0 or state == 1:
            if state == 0:
                prior = prior0
            else:
                prior = _predict(posterior, sm00, sm01, sm10, sm11)
            posterior = prior * lrd[step]
            if posterior > ems_upper or posterior > la_upper:
                local = True
                if posterior > ems_upper:
                    ems = True
                    state = 3
                else:
                    state = 2
                alarm_start = step
                if ann[step]:
                    urs = INF
                else:
                    tau = _draw(n_draws, state_key, icdf_x, icdf_y)
                    urs = step + tau / dt
                    n_draws += 1
            else:
                state = 1
        else:
            if ann[step]:
                urs = INF
            t_idx = step - alarm_start
            # Bayesian evidence from "no user response yet": S(t-1)/S(t). The survival table
            # covers the user-response support; beyond it S is flat and the ratio is 1.
            if t_idx < n_sf:
                LRA = sf_table[t_idx - 1] / sf_table[t_idx]
            else:
                LRA = 1.0
            prior = _predict(posterior, sm00, sm01, sm10, sm11)
            if step >= urs:
                # the wearer responded in this step: response evidence only, no non-response evidence
                posterior = prior * lrd[step] * UILLR_exp
                state = 1
            elif state == 2:
                posterior = prior * lrd[step] * LRA
                if posterior > ems_upper:
                    local = True
                    ems = True
                    state = 3
                elif posterior < la_lower:
                    state = 1
                else:
                    local = True
            else:
                posterior = prior * lrd[step] * LRA
                if posterior < la_lower:
                    state = 1
                elif posterior < ems_lower:
                    local = True
                    state = 2
                else:
                    local = True
                    ems = True

        if local and not local_prev:
            c = _classify(step, has_event, lo, hi)
            if c == 0:
                la_before += 1.0
            elif c == 1:
                la_in += 1.0
        if ems and not ems_prev:
            c = _classify(step, has_event, lo, hi)
            if c == 0:
                ems_before += 1.0
            elif c == 1:
                if ems_first < 0.0:
                    ems_first = float(step)
                ems_in += 1.0
        local_prev = local
        ems_prev = ems

    _finalize(out, has_event, onset, n, dt, la_before, la_in, ems_before, ems_in, ems_first)
    out[9] = n_draws


@njit(cache=True)
def simulate_record(out, policy, params, lrd, ann, onset, prior0, sm, dt, bounds, m0, m1,
                    state_key, icdf_x, icdf_y, sf_table):
    if policy == FDGP:
        _run_fdgp(out, params, lrd, ann, onset, prior0, sm, dt, bounds, m0, m1, state_key, icdf_x, icdf_y)
    else:
        _run_eagp(out, params, lrd, ann, onset, prior0, sm, dt, bounds, m0, m1, state_key, icdf_x, icdf_y, sf_table)


# ---------------------------------------------------------------------------
# Evaluators
# ---------------------------------------------------------------------------

@njit(parallel=True, cache=True)
def evaluate_batch(policy, P, lrd_all, ann_all, offsets, onsets, rec_keys, prior0, sm, dt, bounds,
                   m0, m1, stream_key, R, rep_block, icdf_x, icdf_y, sf_table):
    """Sum of the per-record stats over records and R replications for every candidate row of P.

    Replication 0 of every (candidate, record) pair is simulated first. A pair that
    consumed no random draw is deterministic, so its replications are all identical and it
    is counted R times without re-simulating (exact). The remaining pairs are simulated in
    blocks of `rep_block` replications in parallel. The reduction order is fixed, so
    results do not depend on the number of threads.
    """
    n_cand = P.shape[0]
    n_rec = offsets.shape[0] - 1
    n_pairs = n_cand * n_rec

    first = np.zeros((n_pairs, N_STATS))
    for p in prange(n_pairs):
        c = p // n_rec
        j = p % n_rec
        a = offsets[j]
        b = offsets[j + 1]
        state = stream_state(stream_key, 0, rec_keys[j])
        simulate_record(first[p], policy, P[c], lrd_all[a:b], ann_all[a:b], onsets[j], prior0, sm, dt, bounds,
                        m0, m1, state, icdf_x, icdf_y, sf_table)

    blocks_per_pair = (R - 1 + rep_block - 1) // rep_block
    n_tasks = 0
    for p in range(n_pairs):
        if first[p, 9] > 0 and R > 1:
            n_tasks += blocks_per_pair
    task_pair = np.empty(n_tasks, dtype=np.int64)
    task_start = np.empty(n_tasks, dtype=np.int64)
    t = 0
    for p in range(n_pairs):
        if first[p, 9] > 0 and R > 1:
            for blk in range(blocks_per_pair):
                task_pair[t] = p
                task_start[t] = 1 + blk * rep_block
                t += 1

    task_sum = np.zeros((n_tasks, N_OUT))
    for t in prange(n_tasks):
        p = task_pair[t]
        c = p // n_rec
        j = p % n_rec
        a = offsets[j]
        b = offsets[j + 1]
        buf = np.zeros(N_STATS)
        stop = min(task_start[t] + rep_block, R)
        for rep in range(task_start[t], stop):
            state = stream_state(stream_key, rep, rec_keys[j])
            simulate_record(buf, policy, P[c], lrd_all[a:b], ann_all[a:b], onsets[j], prior0, sm, dt, bounds,
                            m0, m1, state, icdf_x, icdf_y, sf_table)
            for s in range(N_OUT):
                task_sum[t, s] += buf[s]

    out = np.zeros((n_cand, N_OUT))
    for p in range(n_pairs):
        c = p // n_rec
        if first[p, 9] > 0:
            for s in range(N_OUT):
                out[c, s] += first[p, s]
        else:
            for s in range(N_OUT):
                out[c, s] += first[p, s] * R
    for t in range(n_tasks):
        c = task_pair[t] // n_rec
        for s in range(N_OUT):
            out[c, s] += task_sum[t, s]
    return out
