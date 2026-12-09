"""Mechanism analysis: how EAGP's grace period adapts to the evidence (python -m ohca mechanism).

Manuscript: Methods, "Mechanism analysis"; Results, "Mechanism analysis".

One solution per split and policy at the same clinical requirements: the lowest EMSA-FAR with EMSA-Se >= 80% and
AA-time <= 30 s on the validation front (OPERATING_POINT). It is re-simulated on the test participants with the
recordings, random streams and replications of the main experiment (no re-tuning), with two additions:

  Silent wearer   at every local-alarm start, a copy of the policy continues with a wearer who does not respond and
                  records the time to the EMS alarm, up to CAP = 60 s (the end of the response-time curve).
                  Branching keeps exactly the alarms of the main experiment. The time is estimated with a
                  Kaplan-Meier estimator, censored at the record end, and summarised as the restricted mean over CAP s.
  Alarm outcomes  every local alarm gets one outcome: cancelled by the wearer, cancelled automatically (from the local
                  or the EMS alarm), escalated to EMS and never cancelled, or still active at the record end.

An alarm is an arrest alarm when it starts inside the detection window, otherwise a false alarm.

Reported: the splits with such a solution; median [IQR] EMSA-FAR and AA-time; median [IQR] mean time to the EMS
alarm for arrest and false alarms; the one-sided corrected repeated k-fold t-test of EAGP's difference false - arrest
(FDGP: 0 by design, asserted); the splits in which EAGP cancelled a false local alarm automatically; and the splits in
which tau_LA_down lies below the lowest posterior odds reachable during an alarm (automatic cancellation disabled).

The kernel `_run` is the production policy kernel (kernels._run_fdgp / _run_eagp) with identical arithmetic plus the
bookkeeping above; every re-simulated solution must reproduce the production statistics exactly (checked).
"""
from __future__ import annotations

import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import List, Sequence

import numba
import numpy as np
import pandas as pd
import scipy.stats
from numba import njit, prange

from . import cache, stats
from .config import Config
from .cv import FoldId
from .kernels import (FDGP, INF, N_OUT, N_STATS, _classify, _draw, _finalize, _predict, eagp_thresholds,
                      fdgp_threshold, stream_state)
from .metrics import SECONDS_PER_DAY
from .pipeline import POLICIES, Pipeline
from .simulation import OBJECTIVES

VERSION = 6                      # bump when the per-solution output changes
OPERATING_POINT = (0.8, 30.0)    # EMSA-Se >= 80% and AA-time <= 30 s on the validation front
CAP = 60                         # s
MIN_ALARMS = 5                   # per alarm class and solution (summed over replications)
CLASSES = ('false', 'true')
A_FIELDS = ('activations', 'user_cancel', 'auto_LA_to_normal', 'auto_EMS_to_normal', 'escalate_EMS', 'end_of_data',
            'auto_EMS_to_LA')
A_OUTCOMES = A_FIELDS[1:6]       # one per activation; add up to the activations
AUTOMATIC = (2, 3, 6)            # automatic transitions: FDGP has none (asserted)
B_FIELDS = ('alarms', 'censored_record_end', 'sum_G_cap', 'censored')   # censored: no EMS alarm within CAP s
N_A, N_B = len(A_FIELDS), len(B_FIELDS)


# ---------------------------------------------------------------------------
# Kernel
# ---------------------------------------------------------------------------

@njit(cache=True)
def _branch(policy, k0, posterior, lrd, sm, expiry, ems_upper, la_lower, sf_table):
    """Continue the policy from a local-alarm start at step k0 with a silent wearer for at most
    CAP s or until the record ends. Returns (seconds, code): code 0 = EMS alarm after that many
    seconds; 1 = no EMS alarm within CAP s (or the evidence cancels the alarm first; seconds = CAP);
    2 = the record ends first (censored at that many seconds)."""
    sm00 = sm[0, 0]; sm01 = sm[0, 1]; sm10 = sm[1, 0]; sm11 = sm[1, 1]
    n_sf = sf_table.shape[0]
    last = lrd.shape[0] - 1
    for step in range(k0 + 1, min(k0 + CAP, last) + 1):
        prior = _predict(posterior, sm00, sm01, sm10, sm11)
        if policy == FDGP:
            posterior = prior * lrd[step]
            if step >= expiry:
                return step - k0, 0
        else:
            t_idx = step - k0
            LRA = sf_table[t_idx - 1] / sf_table[t_idx] if t_idx < n_sf else 1.0
            posterior = prior * lrd[step] * LRA
            if posterior > ems_upper:
                return step - k0, 0
            if posterior < la_lower:
                return CAP, 1
    if k0 + CAP > last:
        return last - k0, 2
    return CAP, 1


@njit(cache=True)
def _run(stats_out, a_cnt, b_acc, g_hist, c_hist, policy, params, lrd, ann, onset, prior0, sm, dt, bounds, m0, m1,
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
                prior = prior0
            else:
                prior = _predict(posterior, sm00, sm01, sm10, sm11)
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
            prior = _predict(posterior, sm00, sm01, sm10, sm11)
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
            prior = _predict(posterior, sm00, sm01, sm10, sm11)
            if step >= urs:
                posterior = prior * lrd[step] * UILLR_exp; state = 1; cancel_user = True   # responded: no LRA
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
            if started == 3:
                g = 0; code = 0
            else:
                g, code = _branch(policy, step, posterior, lrd, sm, expiry, ems_upper, la_lower, sf_table)
            b_acc[cls, 0] += 1.0
            if code == 2:
                b_acc[cls, 1] += 1.0
                c_hist[cls, g] += 1.0
            else:
                b_acc[cls, 2] += g
                if code == 1:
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
def _simulate(policy, params, lrd_all, ann_all, offsets, onsets, rec_keys, prior0, sm, dt, bounds, m0, m1,
              stream_key, R, icdf_x, icdf_y, sf_table):
    n_rec = offsets.shape[0] - 1
    st = np.zeros((n_rec, N_OUT)); a = np.zeros((n_rec, 2, N_A)); b = np.zeros((n_rec, 2, N_B))
    g = np.zeros((n_rec, 2, CAP + 1)); cz = np.zeros((n_rec, 2, CAP + 1))
    for j in prange(n_rec):
        lo = offsets[j]; hi = offsets[j + 1]
        buf = np.zeros(N_STATS)
        for rep in range(R):
            key = stream_state(stream_key, rep, rec_keys[j])
            _run(buf, a[j], b[j], g[j], cz[j], policy, params, lrd_all[lo:hi], ann_all[lo:hi], onsets[j], prior0, sm, dt,
                 bounds, m0, m1, key, icdf_x, icdf_y, sf_table)
            for s in range(N_OUT):
                st[j, s] += buf[s]
    return st, a, b, g, cz


def simulate(ev, P: np.ndarray):
    """One solution on the evaluator's records: (stats[N_OUT], a_cnt[2, N_A], b_acc[2, N_B], g_hist[2, CAP + 1],
    c_hist[2, CAP + 1]), summed over records and replications; index 0 = false alarms, 1 = arrest alarms."""
    r, u = ev.records, ev.user_response
    st, a, b, g, c = _simulate(ev.policy_id, P, r.lrd_all, r.ann_all, r.offsets, r.onsets, r.rec_keys, ev.prior0, ev.sm,
                            ev.dt, ev.bounds, ev.m0, ev.m1, ev.stream_key, ev.replications, u.icdf_x, u.icdf_y, u.sf_table)
    return st.sum(0), a.sum(0), b.sum(0), g.sum(0), c.sum(0)



def operating_point(pipeline: Pipeline, fold: FoldId, policy: str) -> int:
    """Index of the solution with the lowest EMSA-FAR among those with EMSA-Se >= 80% and AA-time <= 30 s on the
    validation front (ties: the first), or -1. The same index on the test front is the same solution."""
    se_min, aa_max = OPERATING_POINT
    val = pipeline.pareto(fold, 'val', policy).pareto_front
    se = np.array([v['EMSA_sensitivity'] for v in val])
    far = np.array([v['EMSA_false_alarm_rate'] for v in val])
    aa = np.array([v['EMS_response_time'] for v in val])
    ok = np.flatnonzero((se >= se_min) & (aa <= aa_max))
    return int(ok[np.argmin(far[ok])]) if len(ok) else -1


def _fdgp_wait_is_grace(g: np.ndarray, P: np.ndarray) -> bool:
    """FDGP escalates every alarm after its grace period rounded up to whole seconds (at least 1 s)."""
    expected = max(1, math.ceil(P[2]))
    return all(g[c].sum() == g[c, expected] for c in (0, 1))   # alarms censored at the record end are not in g


def _task(args) -> List[dict]:
    """Re-simulate the operating-point solution of one fold and policy (empty if the fold has none)."""
    config, fold_text, policy = args
    numba.set_num_threads(1)
    pipeline = Pipeline(config, progress=False)
    fold = FoldId.parse(fold_text)
    i = operating_point(pipeline, fold, policy)
    if i < 0:
        return []
    ev = pipeline.evaluator(fold, 'test', policy)
    X = np.array([[pipeline.pareto(fold, 'test', policy).pareto_set[i][v] for v in ev.variables]])
    P = ev.params(X)[0]
    st, a, b, g, cz = simulate(ev, P)
    if not np.array_equal(st, ev.stats(X)[0][:N_OUT]):
        raise RuntimeError(f'{fold_text} {policy}: statistics differ from the production kernel')
    if policy == 'FDGP' and (a[:, list(AUTOMATIC)].sum() > 0 or not _fdgp_wait_is_grace(g, P)):
        raise RuntimeError(f'{fold_text} FDGP: automatic transition or wait other than the grace period')
    row = {'fold': fold_text, 'policy': policy, 'solution': i, **dict(zip(OBJECTIVES, ev.objectives_from_stats(st)[0]))}
    for ci, c in enumerate(CLASSES):
        row.update({f'A_{c}_{f}': a[ci, k] for k, f in enumerate(A_FIELDS)})
        row.update({f'B_{c}_{f}': b[ci, k] for k, f in enumerate(B_FIELDS)})
        row.update({f'G_{c}_{t}': g[ci, t] for t in range(CAP + 1)})
        row.update({f'C_{c}_{t}': cz[ci, t] for t in range(CAP + 1)})
    if policy == 'EAGP':
        # During an alarm the posterior odds are predict(previous) * LR * LRA, with predict(.) >= sm01 / sm00 and
        # LRA >= 1, so they never fall below this floor on these records.
        floor = ev.sm[0, 1] / ev.sm[0, 0] * float(ev.records.lrd_all.min())
        row['tau_LA_down_unreachable'] = bool(eagp_thresholds(P, ev.bounds)[0] < floor)
    return [row]


def _compile() -> None:
    zb = np.zeros(70, dtype=np.bool_)
    sm = np.eye(2) * 0.5 + 0.25
    for policy in (0, 1):
        _simulate(policy, np.zeros(5), np.ones(70), zb, np.array([0, 70], dtype=np.int64), np.array([-1.0]),
                  np.zeros(1, dtype=np.uint64), 1e-3, sm, 1.0, np.array([1e-18, 1e-3, 1e7]), -10.0, 90.0, np.uint64(1), 1,
                  np.array([0.0, 1.0]), np.array([0.0, 10.0]), np.ones(100))


def _path(config: Config) -> Path:
    return config.paths.resolve('output_dir') / 'mechanism' / f'solutions_v{VERSION}.pkl'


def simulate_all(pipeline: Pipeline, folds: Sequence[FoldId], workers: int) -> pd.DataFrame:
    """One row per fold and policy with an operating point (cached; key: the optimize stage hash and the folds)."""
    config = pipeline.config
    names = [f'{f.r}:{f.k}' for f in folds]
    stage_hash = f'{config.stage_hash("optimize")}-mechanism{VERSION}'
    path = _path(config)
    if cache.is_valid(path, stage_hash):
        d = cache.load_pickle(path, stage_hash)
        if set(names) <= set(d.attrs.get('folds', ())):
            return d[d.fold.isin(names)].copy()
    _compile()
    tasks = [(config, f, policy) for f in names for policy in POLICIES]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        d = pd.DataFrame([row for rows in pool.map(_task, tasks) for row in rows])
    d.attrs['folds'] = tuple(names)
    cache.save_pickle(path, d, stage_hash, {'folds': len(names)})
    return d


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------

def _km(g: np.ndarray, c: np.ndarray, n_no_ems: float) -> np.ndarray:
    """Kaplan-Meier P(no EMS alarm by t), t = 0..CAP, from event counts g[t] (g[CAP] includes the n_no_ems alarms
    without an EMS alarm within CAP s) and counts c[t] censored at the record end after t s."""
    e = g.astype(float).copy()
    e[CAP] -= n_no_ems
    at_risk = g.sum() + c.sum() - np.concatenate([[0.0], np.cumsum(e + c)[:-1]])
    with np.errstate(invalid='ignore', divide='ignore'):
        h = np.where(at_risk > 0, e / at_risk, 0.0)
    return np.cumprod(1.0 - h)



def _median_iqr(v: pd.Series, nd: int) -> str:
    q1, med, q3 = np.nanpercentile(v.to_numpy(float), [25, 50, 75])
    return f'{med:.{nd}f} [{q1:.{nd}f} to {q3:.{nd}f}]'


def summarise(d: pd.DataFrame, header: List[str], rho: float, output_dir: Path) -> str:
    """The numbers of the mechanism paragraph (mechanism.txt) and one row per fold and policy (mechanism_per_fold.csv).
    rho = n_test / n_train of the corrected repeated k-fold variance."""
    for c in CLASSES:
        act = d[f'A_{c}_activations']
        if not np.allclose(sum(d[f'A_{c}_{f}'] for f in A_OUTCOMES), act):
            raise RuntimeError('alarm outcomes do not add up to the activations')
        d[f'auto_cancel_{c}'] = d[f'A_{c}_auto_LA_to_normal']
        S = np.array([_km(r[[f'G_{c}_{t}' for t in range(CAP + 1)]].to_numpy(float),
                          r[[f'C_{c}_{t}' for t in range(CAP + 1)]].to_numpy(float), r[f'B_{c}_censored'])
                      for _, r in d.iterrows()])
        S[(d[f'B_{c}_alarms'] < MIN_ALARMS).to_numpy()] = np.nan
        d[f'time_to_ems_{c}'] = S[:, :CAP].sum(1)        # restricted mean time to the EMS alarm over CAP s
    d['difference'] = d.time_to_ems_false - d.time_to_ems_true
    if not np.allclose(d.loc[d.policy == 'FDGP', 'difference'].dropna(), 0.0):
        raise RuntimeError('FDGP difference false - arrest is not 0')
    d['EMSA_FAR_per_day'] = d.EMSA_false_alarm_rate * SECONDS_PER_DAY

    e = d[d.policy == 'EAGP']
    diff = e.difference.dropna().to_numpy(float)
    n = len(diff)
    if n >= 2:
        mean, lo, hi, se = stats.corrected_mean_ci(diff, np.zeros(n), 1.0 / n + rho)
        t = mean / se
        test = (f'EAGP difference false - arrest: {mean:.1f} s (95% CI {lo:.1f} to {hi:.1f}), t = {t:.2f}, df = {n - 1}, '
                f'one-sided p = {scipy.stats.t.sf(t, n - 1):.2g}. FDGP: 0 by design.')
    else:
        test = f'EAGP difference false - arrest: not testable ({n} splits with >= {MIN_ALARMS} alarms of each class).'
    n_pol = {pol: int((d.policy == pol).sum()) for pol in POLICIES}
    both = len(set(d.fold[d.policy == POLICIES[0]]) & set(d.fold[d.policy == POLICIES[1]]))
    lines = header + [
        f'One solution per split and policy: the lowest EMSA-FAR with EMSA-Se >= {OPERATING_POINT[0]:.0%} and AA-time <= '
        f'{OPERATING_POINT[1]:g} s on the validation front, re-simulated on the test participants (no re-tuning).',
        f'Splits with such a solution: {both} for both policies (FDGP {n_pol["FDGP"]}, EAGP {n_pol["EAGP"]}).', '',
        f'Median [IQR] over splits{"":34s}{"FDGP":>24s}{"EAGP":>24s}']
    for col, label, nd in (('EMSA_FAR_per_day', 'EMSA-FAR [alarms/day]', 3), ('EMS_response_time', 'AA-time [s]', 1),
                           ('time_to_ems_true', f'silent wearer, arrest alarms: mean time to EMS alarm [s]', 1),
                           ('time_to_ems_false', f'silent wearer, false alarms: mean time to EMS alarm [s]', 1)):
        lines.append(f'{label:58s}' + ''.join(f'{_median_iqr(d.loc[d.policy == pol, col], nd):>24s}' for pol in POLICIES))
    lines += ['', f'Mean time = restricted mean over the first {CAP} s of the Kaplan-Meier curve (censored at the record end).',
              test,
              f'EAGP cancelled a false local alarm automatically in {int((e.auto_cancel_false > 0).sum())} of {len(e)} splits.',
              f'EAGP tau_LA_down below the lowest posterior odds reachable during an alarm (automatic cancellation disabled): '
              f'{int(e.tau_LA_down_unreachable.sum())} of {len(e)} splits.']
    cols = ['fold', 'policy', 'solution', *OBJECTIVES, 'EMSA_FAR_per_day', 'time_to_ems_true', 'time_to_ems_false',
            'difference', 'A_false_activations', 'auto_cancel_false', 'tau_LA_down_unreachable']
    d[cols].to_csv(output_dir / 'mechanism_per_fold.csv', index=False)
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
    if d.empty or set(d.policy) != set(POLICIES):
        print('Mechanism analysis: no split has a solution at the operating point for both policies')
        return
    cf = correction_factor(config, len(folds), len(pipeline.participants))
    print(summarise(d, header(config, folds, cf, 'Mechanism analysis'), cf - 1.0 / len(folds), output_dir))
