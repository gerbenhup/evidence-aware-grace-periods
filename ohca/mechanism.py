"""Mechanism analysis: why EAGP outperforms FDGP (python -m ohca mechanism).

All tuned solutions on every fold's test front are re-simulated (no re-tuning) with the test
records, random streams and replications of the main experiment. One simulation answers two
questions:

A  Does EAGP use automatic cancellation? Every local alarm is followed until it ends and gets one
   outcome: cancelled by the wearer, cancelled automatically (from the local or the EMS alarm),
   escalated to EMS and never cancelled, or still active when the record ends. Downgrades from EMS
   alarm to local alarm are counted as events.
B  How long does each policy wait before alerting EMS if the wearer does not respond? At every
   real local-alarm start a copy of the policy continues with a silent wearer and records the time
   to the EMS alarm, up to CAP = 60 s (the end of the response-time curve and the largest grace
   period). Branching keeps exactly the alarms of the main experiment; switching the wearer off
   for the whole record would change which alarms occur. Alarms with less than CAP s of record
   left are excluded.

An alarm is an arrest alarm when it starts inside the detection window, otherwise a false alarm.

Every number is a mean over the solutions of a fold, then over folds, with the corrected repeated
k-fold 95% CI; means add up (outcomes to 1,000 per 1,000 alarms; difference = false - arrest).
The one test: EAGP's difference in mean time to the EMS alarm (false - arrest) > 0, one-sided.
FDGP's difference is 0 by design (asserted).

The kernel `_run` is the production policy kernel (kernels._run_fdgp / _run_eagp) with identical
arithmetic plus the bookkeeping above; every re-simulated solution must reproduce its stored
objectives, and the first CHECK_N solutions per fold and policy the production statistics exactly.
"""
from __future__ import annotations

import math
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import List, Sequence, Tuple

import numba
import numpy as np
import pandas as pd
import scipy.stats
from numba import njit, prange

from . import cache, plots, stats
from .config import THRESHOLD_RANGE, Config
from .cv import FoldId
from .kernels import (FDGP, INF, N_OUT, N_STATS, _classify, _draw, _finalize, eagp_thresholds, fdgp_threshold,
                      stream_state)
from .pipeline import POLICIES, Pipeline
from .simulation import OBJECTIVES

VERSION = 1                 # bump when the per-solution output changes
CAP = 60                    # s
MIN_ALARMS = 5              # per alarm class and solution (summed over replications)
CHUNK = 150                 # solutions per parallel task
CHECK_N = 10                # solutions per fold and policy checked against the production kernel
CLASSES = ('false', 'true')
A_FIELDS = ('activations', 'user_cancel', 'auto_LA_to_normal', 'auto_EMS_to_normal', 'escalate_EMS', 'end_of_data',
            'auto_EMS_to_LA')
A_OUTCOMES = A_FIELDS[1:6]  # one per activation; add up to the activations
B_FIELDS = ('alarms', 'excluded_short_record', 'sum_G_cap', 'censored')
N_A, N_B = len(A_FIELDS), len(B_FIELDS)


# ---------------------------------------------------------------------------
# Kernel
# ---------------------------------------------------------------------------

@njit(cache=True)
def _branch(policy, k0, posterior, lrd, sm, expiry, ems_upper, la_lower, sf_table):
    """Continue the policy from a local-alarm start at step k0 with a silent wearer for at most
    CAP s. Returns (seconds to the EMS alarm, censored); censored (no EMS alarm within CAP s, or the
    evidence cancels the alarm first) returns CAP."""
    sm00 = sm[0, 0]; sm01 = sm[0, 1]; sm10 = sm[1, 0]; sm11 = sm[1, 1]
    n_sf = sf_table.shape[0]
    for step in range(k0 + 1, k0 + CAP + 1):
        prior = (sm01 + sm11 * posterior) / (sm00 + sm10 * posterior)
        if policy == FDGP:
            posterior = prior * lrd[step]
            if step >= expiry:
                return step - k0, False
        else:
            t_idx = step - k0
            LRA = sf_table[t_idx - 1] / sf_table[t_idx] if t_idx < n_sf else 1.0
            posterior = prior * lrd[step] * LRA
            if posterior > ems_upper:
                return step - k0, False
            if posterior < la_lower:
                return CAP, True
    return CAP, True


@njit(cache=True)
def _run(stats_out, a_cnt, b_acc, g_hist, policy, params, lrd, ann, onset, prevalence, sm, dt, bounds, m0, m1,
         state_key, icdf_x, icdf_y, sf_table):
    sm00 = sm[0, 0]; sm01 = sm[0, 1]; sm10 = sm[1, 0]; sm11 = sm[1, 1]
    UILLR_exp = math.exp(params[0])
    if policy == FDGP:
        threshold = fdgp_threshold(params, bounds)
        grace_period = params[2]
        la_lower = 0.0; la_upper = 0.0; ems_lower = 0.0; ems_upper = 0.0
    else:
        threshold = 0.0; grace_period = 0.0
        la_lower, la_upper, ems_lower, ems_upper = eagp_thresholds(params, bounds)
    n_sf = sf_table.shape[0]
    n = lrd.shape[0]
    has_event = onset >= 0.0
    lo = onset + m0 / dt
    hi = onset + m1 / dt

    state = 0; posterior = 0.0; expiry = 0.0; urs = 0.0; alarm_start = 0; n_draws = 0
    local_prev = False; ems_prev = False
    la_before = 0.0; la_in = 0.0; ems_before = 0.0; ems_in = 0.0; ems_first = -1.0
    active = False; cls = 0; escalated = False

    for step in range(n):
        local = False; ems = False
        prev_state = state
        started = 0; escalate_now = False; cancel_user = False; to_normal = False; to_la = False

        if state == 0 or state == 1:
            if state == 0:
                prior = prevalence / (1.0 - prevalence)
            else:
                prior = (sm01 + sm11 * posterior) / (sm00 + sm10 * posterior)
            posterior = prior * lrd[step]
            if policy == FDGP:
                if posterior > threshold:
                    local = True; state = 2; started = 2
                    expiry = step + grace_period / dt
                else:
                    state = 1
            else:
                if posterior > ems_upper or posterior > la_upper:
                    local = True
                    if posterior > ems_upper:
                        ems = True; state = 3; started = 3
                    else:
                        state = 2; started = 2
                    alarm_start = step
                else:
                    state = 1
            if started > 0:
                if ann[step]:
                    urs = INF
                else:
                    tau = _draw(n_draws, state_key, icdf_x, icdf_y)
                    urs = step + tau / dt
                    n_draws += 1
        elif policy == FDGP:
            if ann[step]:
                urs = INF
            prior = (sm01 + sm11 * posterior) / (sm00 + sm10 * posterior)
            if step >= urs:
                posterior = prior * lrd[step] * UILLR_exp; state = 1; cancel_user = True
            elif state == 2 and step >= expiry:
                posterior = prior * lrd[step]; local = True; ems = True; state = 3; escalate_now = True
            else:
                posterior = prior * lrd[step]; local = True; ems = state == 3
        else:
            if ann[step]:
                urs = INF
            t_idx = step - alarm_start
            LRA = sf_table[t_idx - 1] / sf_table[t_idx] if t_idx < n_sf else 1.0
            prior = (sm01 + sm11 * posterior) / (sm00 + sm10 * posterior)
            if step >= urs:
                posterior = prior * lrd[step] * LRA * UILLR_exp; state = 1; cancel_user = True
            elif state == 2:
                posterior = prior * lrd[step] * LRA
                if posterior > ems_upper:
                    local = True; ems = True; state = 3; escalate_now = True
                elif posterior < la_lower:
                    state = 1; to_normal = True
                else:
                    local = True
            else:
                posterior = prior * lrd[step] * LRA
                if posterior < la_lower:
                    state = 1; to_normal = True
                elif posterior < ems_lower:
                    local = True; state = 2; to_la = True
                else:
                    local = True; ems = True

        # standard statistics (identical to the production kernel)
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

        # A: one outcome per local alarm
        if started > 0:
            active = True
            cls = 1 if (has_event and lo <= step and step <= hi) else 0
            escalated = started == 3
            a_cnt[cls, 0] += 1.0
            # B: branch off with a silent wearer
            if n - 1 - step < CAP:
                b_acc[cls, 1] += 1.0
            else:
                if started == 3:
                    g = 0; censored = False
                else:
                    g, censored = _branch(policy, step, posterior, lrd, sm, expiry, ems_upper, la_lower, sf_table)
                b_acc[cls, 0] += 1.0
                b_acc[cls, 2] += g
                if censored:
                    b_acc[cls, 3] += 1.0
                g_hist[cls, g] += 1.0
        elif active:
            if escalate_now:
                escalated = True
            if to_la:
                a_cnt[cls, 6] += 1.0
            if cancel_user:
                a_cnt[cls, 1] += 1.0
                active = False
            if to_normal:
                a_cnt[cls, 2 if prev_state == 2 else 3] += 1.0
                active = False
    if active:
        a_cnt[cls, 4 if escalated else 5] += 1.0
    _finalize(stats_out, has_event, onset, n, dt, la_before, la_in, ems_before, ems_in, ems_first)
    stats_out[9] = n_draws


@njit(parallel=True, cache=True)
def _simulate(policy, params, lrd_all, ann_all, offsets, onsets, rec_keys, prevalence, sm, dt, bounds, m0, m1,
              stream_key, R, icdf_x, icdf_y, sf_table):
    n_rec = offsets.shape[0] - 1
    st = np.zeros((n_rec, N_OUT)); a = np.zeros((n_rec, 2, N_A)); b = np.zeros((n_rec, 2, N_B))
    g = np.zeros((n_rec, 2, CAP + 1))
    for j in prange(n_rec):
        lo = offsets[j]; hi = offsets[j + 1]
        buf = np.zeros(N_STATS)
        for rep in range(R):
            key = stream_state(stream_key, rep, rec_keys[j])
            _run(buf, a[j], b[j], g[j], policy, params, lrd_all[lo:hi], ann_all[lo:hi], onsets[j], prevalence, sm, dt,
                 bounds, m0, m1, key, icdf_x, icdf_y, sf_table)
            for s in range(N_OUT):
                st[j, s] += buf[s]
    return st, a, b, g


def simulate(ev, P: np.ndarray):
    """One solution on the evaluator's records: (stats[N_OUT], a_cnt[2, N_A], b_acc[2, N_B], g_hist[2, CAP + 1])."""
    r, u = ev.records, ev.user_response
    st, a, b, g = _simulate(ev.policy_id, P, r.lrd_all, r.ann_all, r.offsets, r.onsets, r.rec_keys, ev.prevalence, ev.sm,
                            ev.dt, ev.bounds, ev.m0, ev.m1, ev.stream_key, ev.replications, u.icdf_x, u.icdf_y, u.sf_table)
    return st.sum(0), a.sum(0), b.sum(0), g.sum(0)


def cancel_thresholds(params: np.ndarray, bounds: np.ndarray) -> Tuple[float, float]:
    """EAGP's (tau_LA_down, tau_EMS_down) in odds."""
    la_lower, _, ems_lower, _ = eagp_thresholds(params, bounds)
    return la_lower, ems_lower


# ---------------------------------------------------------------------------
# Re-simulation of all tuned solutions (parallel over chunks of solutions)
# ---------------------------------------------------------------------------

def _task(args) -> List[dict]:
    config, fold_text, policy, start, stop = args
    pipeline = Pipeline(config, progress=False)
    fold = FoldId.parse(fold_text)
    ev = pipeline.evaluator(fold, 'test', policy)
    front = pipeline.pareto(fold, 'test', policy)
    o_star = config.threshold_bounds[1]
    rows = []
    for i in range(start, min(stop, len(front.pareto_set))):
        dv, stored = front.pareto_set[i], front.pareto_front[i]
        X = np.array([[dv[v] for v in ev.variables]])
        P = ev.params(X)[0]
        st, a, b, g = simulate(ev, P)
        if i < CHECK_N and not np.array_equal(st, ev.stats(X)[0]):
            raise RuntimeError(f'{fold_text} {policy} solution {i}: statistics differ from the production kernel')
        obj = ev.objectives_from_stats(st)[0]
        if not np.allclose(obj, [stored[o] for o in OBJECTIVES], rtol=1e-9, atol=1e-12):
            raise RuntimeError(f'{fold_text} {policy} solution {i}: objectives differ from the stored front')
        if policy == 'FDGP' and (a[:, [2, 3, 6]].sum() > 0 or not _fdgp_wait_is_grace(g, P)):
            raise RuntimeError(f'{fold_text} FDGP solution {i}: automatic transition or wait other than the grace period')
        row = {'fold': fold_text, 'policy': policy, 'solution': i, **dict(zip(OBJECTIVES, obj))}
        for ci, c in enumerate(CLASSES):
            row.update({f'A_{c}_{f}': a[ci, k] for k, f in enumerate(A_FIELDS)})
            row.update({f'B_{c}_{f}': b[ci, k] for k, f in enumerate(B_FIELDS)})
            row.update({f'G_{c}_{t}': g[ci, t] for t in range(CAP + 1)})
        if policy == 'EAGP':
            la_lo, ems_lo = cancel_thresholds(P, ev.bounds)
            row['log10_tau_LA_down_over_Ostar'] = math.log10(la_lo / o_star)
            row['log10_tau_EMS_down_over_Ostar'] = math.log10(ems_lo / o_star)
        rows.append(row)
    return rows


def _fdgp_wait_is_grace(g: np.ndarray, P: np.ndarray) -> bool:
    """FDGP escalates every alarm after its grace period rounded up to whole seconds (at least 1 s)."""
    expected = max(1, math.ceil(P[2]))
    return all(g[c].sum() == g[c, expected] for c in (0, 1))


def _compile() -> None:
    zb = np.zeros(70, dtype=np.bool_); sm = np.eye(2) * 0.5 + 0.25
    for policy in (0, 1):
        _simulate(policy, np.zeros(5), np.ones(70), zb, np.array([0, 70], dtype=np.int64), np.array([-1.0]),
                  np.zeros(1, dtype=np.uint64), 1e-3, sm, 1.0, np.array([1e-18, 1e-3, 1e7]), -10.0, 90.0, np.uint64(1), 1,
                  np.array([0.0, 1.0]), np.array([0.0, 10.0]), np.ones(100))


def solutions_path(config: Config) -> Path:
    return config.paths.resolve('output_dir') / 'mechanism' / 'solutions.pkl'


def stage_hash(config: Config) -> str:
    return f'{config.stage_hash("optimize")}-mechanism{VERSION}'


def _single_thread() -> None:
    numba.set_num_threads(1)


def simulate_all(pipeline: Pipeline, folds: Sequence[FoldId], workers: int) -> pd.DataFrame:
    """Per-solution aggregates of every tuned solution of the given folds (cached in output/mechanism/)."""
    config = pipeline.config
    path = solutions_path(config)
    fold_ids = [f'{f.r}:{f.k}' for f in folds]
    if cache.is_valid(path, stage_hash(config)) and cache.read_meta(path).get('folds') == fold_ids:
        return cache.load_pickle(path)
    _compile()
    tasks = [(config, f'{f.r}:{f.k}', policy, start, start + CHUNK)
             for f in folds for policy in POLICIES
             for start in range(0, len(pipeline.pareto(f, 'test', policy).pareto_set), CHUNK)]
    print(f'mechanism: {len(tasks)} tasks of up to {CHUNK} solutions on {workers} workers', flush=True)
    t0, rows = time.perf_counter(), []
    with ProcessPoolExecutor(max_workers=workers, initializer=_single_thread) as pool:
        for k, res in enumerate(pool.map(_task, tasks), start=1):
            rows += res
            if k % 50 == 0 or k == len(tasks):
                print(f'  {k}/{len(tasks)} tasks, {(time.perf_counter() - t0) / 60:.0f} min', flush=True)
    df = pd.DataFrame(rows)
    cache.save_pickle(path, df, stage_hash(config), {'folds': fold_ids, 'solutions': len(df),
                                                     'minutes': round((time.perf_counter() - t0) / 60, 1)})
    return df


# ---------------------------------------------------------------------------
# Summary, test and figures
# ---------------------------------------------------------------------------

def _across_folds(per_fold: pd.Series, cf: float) -> dict:
    v = per_fold.to_numpy(float)
    v = v[np.isfinite(v)]
    m, lo, hi, se = stats.corrected_mean_ci(v, np.zeros_like(v), cf)
    return {'mean': m, 'CI95 low': lo, 'CI95 high': hi, 'se': se}


def _summary(df: pd.DataFrame, col: str, cf: float) -> dict:
    """Mean over each fold's solutions, then over folds with the corrected CI; the median of fold medians as a check."""
    return {**_across_folds(df.groupby('fold')[col].mean(), cf),
            'check: median of fold medians': df.groupby('fold')[col].median().median()}


def _fmt(s: dict, nd: int = 1) -> str:
    return f'{s["mean"]:.{nd}f} ({s["CI95 low"]:.{nd}f} to {s["CI95 high"]:.{nd}f})'


def _row(table: pd.DataFrame, **match) -> pd.Series:
    """The single row of `table` whose columns equal `match`."""
    return table.loc[np.logical_and.reduce([table[k] == v for k, v in match.items()])].iloc[0]


def summarise(d: pd.DataFrame, config: Config, header: List[str], cf: float, output_dir: Path) -> str:
    n_folds = d.fold.nunique()
    df_t = n_folds - 1

    # ---- A: outcome of every local alarm (wearer responds) ----
    for c in CLASSES:
        act = d[f'A_{c}_activations'].where(d[f'A_{c}_activations'] > 0)
        for f in A_FIELDS[1:]:
            d[f'A_{c}_{f}_per1000'] = 1000 * d[f'A_{c}_{f}'] / act
        if not np.allclose(sum(d[f'A_{c}_{f}_per1000'] for f in A_OUTCOMES).dropna(), 1000):
            raise RuntimeError('alarm outcomes do not add up to the activations')
    auto = sum(d[f'A_{c}_{f}'] for c in CLASSES for f in ('auto_LA_to_normal', 'auto_EMS_to_normal', 'auto_EMS_to_LA'))
    d['any_automatic'] = 100.0 * (auto > 0)
    d['any_automatic_cancel'] = 100.0 * (sum(d[f'A_{c}_{f}'] for c in CLASSES for f in ('auto_LA_to_normal', 'auto_EMS_to_normal')) > 0)
    if d.loc[d.policy == 'FDGP', 'any_automatic'].sum() != 0:
        raise RuntimeError('FDGP logged an automatic transition')

    a_rows = []
    for policy in POLICIES:
        sub = d[d.policy == policy]
        a_rows.append({'policy': policy, 'alarm class': 'both', 'quantity': 'solutions with >= 1 automatic cancellation or downgrade [%]',
                       **_summary(sub, 'any_automatic', cf)})
        a_rows.append({'policy': policy, 'alarm class': 'both', 'quantity': 'solutions with >= 1 automatic cancellation to normal [%]',
                       **_summary(sub, 'any_automatic_cancel', cf)})
        for c in CLASSES:
            for f in A_FIELDS[1:]:
                a_rows.append({'policy': policy, 'alarm class': 'arrest' if c == 'true' else 'false',
                               'quantity': f'{f} per 1,000 local alarms' + ('' if f in A_OUTCOMES else ' (event)'),
                               **_summary(sub, f'A_{c}_{f}_per1000', cf)})
    a_tab = pd.DataFrame(a_rows)
    a_tab.to_csv(output_dir / 'mechanism_cancellation.csv', index=False)

    # ---- B: time to the EMS alarm with a silent wearer ----
    for c in CLASSES:
        n = d[f'B_{c}_alarms']
        d[f'mean_G_{c}'] = np.where(n >= MIN_ALARMS, d[f'B_{c}_sum_G_cap'] / n.where(n > 0, 1), np.nan)
        d[f'censored_{c}'] = np.where(n >= MIN_ALARMS, 100 * d[f'B_{c}_censored'] / n.where(n > 0, 1), np.nan)
    d['included'] = d.mean_G_false.notna() & d.mean_G_true.notna()
    d['difference'] = d.mean_G_false - d.mean_G_true
    if not (d.loc[(d.policy == 'FDGP') & d.included, 'difference'] == 0).all():
        raise RuntimeError('FDGP difference is not 0')

    b_rows, test = [], None
    for policy in POLICIES:
        sub = d[(d.policy == policy) & d.included]
        for col, label in (('mean_G_true', 'mean time to EMS alarm, arrest alarms [s]'),
                           ('mean_G_false', 'mean time to EMS alarm, false alarms [s]'),
                           ('difference', 'difference false - arrest [s]'),
                           ('censored_true', f'arrest alarms without EMS alarm within {CAP} s [%]'),
                           ('censored_false', f'false alarms without EMS alarm within {CAP} s [%]')):
            s = _summary(sub, col, cf)
            row = {'policy': policy, 'quantity': label, **s}
            if policy == 'EAGP' and col == 'difference':
                t = s['mean'] / s['se']
                test = {**s, 't': t, 'p': scipy.stats.t.sf(t, df_t)}
                row.update({'t': t, 'df': df_t, 'p one-sided (difference > 0)': test['p']})
            b_rows.append(row)
        for c in CLASSES:
            excl = d.loc[d.policy == policy, f'B_{c}_excluded_short_record'].sum()
            b_rows.append({'policy': policy, 'quantity': f'{"arrest" if c == "true" else "false"} alarms excluded (< {CAP} s of record left) [%]',
                           'mean': 100 * excl / (excl + d.loc[d.policy == policy, f'B_{c}_alarms'].sum())})
        b_rows.append({'policy': policy, 'quantity': f'solutions included (>= {MIN_ALARMS} alarms of each class)', 'mean': len(sub)})
    b_tab = pd.DataFrame(b_rows)
    b_tab.to_csv(output_dir / 'mechanism_escalation.csv', index=False)

    # ---- figure: % escalated by time since the local alarm ----
    t_crit = scipy.stats.t.ppf(0.975, df_t)
    curves, curve_rows = [], []
    for policy, c, ls, label in (('FDGP', 'true', '-', 'FDGP, arrest & false alarm'),
                                 ('EAGP', 'true', '-', 'EAGP, arrest'), ('EAGP', 'false', '--', 'EAGP, false alarm')):
        sub = d[(d.policy == policy) & d.included]
        g = sub[[f'G_{c}_{t}' for t in range(CAP + 1)]].to_numpy().copy()
        total = g.sum(1, keepdims=True)
        g[:, CAP] -= sub[f'B_{c}_censored'].to_numpy()   # the last bin also holds alarms not escalated within CAP s
        per_fold = pd.DataFrame(100 * np.cumsum(g / total, 1), index=sub.fold.values).groupby(level=0).mean().to_numpy()
        mean = per_fold.mean(0)
        half = t_crit * np.sqrt(cf * per_fold.var(0, ddof=1))
        curves.append((label, plots.COLORS[POLICIES.index(policy)], ls, mean, mean - half, mean + half))
        curve_rows += [{'curve': label, 'time [s]': t, 'escalated [%]': mean[t], 'CI95 low': mean[t] - half[t],
                        'CI95 high': mean[t] + half[t]} for t in range(CAP + 1)]
    pd.DataFrame(curve_rows).to_csv(output_dir / 'mechanism_escalation_curves.csv', index=False)
    plots.escalation_curves(np.arange(CAP + 1), curves, output_dir / 'mechanism_escalation_time')

    pi = config.stochastic_matrix[0, 1]
    e = d[d.policy == 'EAGP']
    plots.cancel_thresholds({'τ$_{LA↓}$': e.log10_tau_LA_down_over_Ostar.to_numpy(),
                             'τ$_{EMS↓}$': e.log10_tau_EMS_down_over_Ostar.to_numpy()},
                            lower_bound=math.log10(THRESHOLD_RANGE[0]), floor=math.log10(pi / (1 - pi) / config.threshold_bounds[1]),
                            output=output_dir / 'mechanism_cancel_thresholds')

    # ---- report ----
    lines = header + [
        'Re-simulation of all tuned solutions on their test folds (no re-tuning; test records, random streams and',
        f'replications of the main experiment). Solutions: FDGP {int((d.policy == "FDGP").sum())}, EAGP {int((d.policy == "EAGP").sum())}.',
        'Values: mean over a fold\'s solutions, then over folds, with the corrected repeated k-fold 95% CI.', '',
        '## A. Wearer responds: outcome of every false local alarm (per 1,000)',
        f'{"":44s}{"FDGP":>26s}{"EAGP":>26s}']
    for f, label in (('user_cancel', 'cancelled by the wearer'), ('auto_LA_to_normal', 'cancelled automatically (local alarm)'),
                     ('auto_EMS_to_normal', 'cancelled automatically (EMS alarm)'), ('escalate_EMS', 'escalated to EMS, never cancelled'),
                     ('end_of_data', 'still active at the end of the record')):
        lines.append(f'{label:44s}' + ''.join(f'{_fmt(_row(a_tab, policy=p, quantity=f"{f} per 1,000 local alarms", **{"alarm class": "false"})):>26s}'
                                              for p in POLICIES))
    s_any = _row(a_tab, policy='EAGP', quantity='solutions with >= 1 automatic cancellation or downgrade [%]')
    s_norm = _row(a_tab, policy='EAGP', quantity='solutions with >= 1 automatic cancellation to normal [%]')
    s_down = _row(a_tab, policy='EAGP', quantity='auto_EMS_to_LA per 1,000 local alarms (event)', **{'alarm class': 'arrest'})
    lines += ['',
              f'EAGP solutions with >= 1 automatic cancellation or downgrade: {_fmt(s_any)}%; with >= 1 cancellation to normal: {_fmt(s_norm)}%',
              f'EAGP downgrades EMS alarm -> local alarm per 1,000 arrest alarms (after EMS was alerted): {_fmt(s_down)}', '',
              f'## B. Wearer silent: time from local alarm to EMS alarm (follow-up {CAP} s)',
              f'{"":44s}{"FDGP":>26s}{"EAGP":>26s}']
    for col_label in ('mean time to EMS alarm, arrest alarms [s]', 'mean time to EMS alarm, false alarms [s]',
                      'difference false - arrest [s]', f'false alarms without EMS alarm within {CAP} s [%]'):
        lines.append(f'{col_label:44s}' + ''.join(f'{_fmt(_row(b_tab, policy=p, quantity=col_label)):>26s}' for p in POLICIES))
    lines += ['',
              f'Test, EAGP difference > 0 (one-sided): t = {test["t"]:.2f}, df = {df_t}, p = {test["p"]:.2g}. FDGP: 0 by design (asserted).',
              f'Excluded alarms (< {CAP} s of record left): arrest {_row(b_tab, policy="EAGP", quantity=f"arrest alarms excluded (< {CAP} s of record left) [%]")["mean"]:.1f}%, '
              f'false {_row(b_tab, policy="EAGP", quantity=f"false alarms excluded (< {CAP} s of record left) [%]")["mean"]:.1f}% (EAGP).',
              'Figures: mechanism_escalation_time (pointwise 95% bands), mechanism_cancel_thresholds (supplementary).']
    text = '\n'.join(lines)
    (output_dir / 'mechanism.txt').write_text(text, encoding='utf-8')
    return text


def run(pipeline: Pipeline, folds: Sequence[FoldId], workers: int) -> None:
    from .analysis import correction_factor, header
    config = pipeline.config
    folds = pipeline.completed_folds(list(folds))
    if len(folds) < 2:
        raise RuntimeError('The mechanism analysis needs at least two completed folds')
    output_dir = config.paths.resolve('results_dir')
    output_dir.mkdir(parents=True, exist_ok=True)
    d = simulate_all(pipeline, folds, workers)
    d = d[d.fold.isin([f'{f.r}:{f.k}' for f in folds])].copy()
    cf = correction_factor(config, len(folds), len(pipeline.participants))
    print(summarise(d, config, header(config, folds, cf, 'Mechanism: why EAGP outperforms FDGP'), cf, output_dir))
