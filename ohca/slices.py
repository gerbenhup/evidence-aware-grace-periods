"""Tier 3: where in the objective space EAGP and FDGP differ, slice by slice.

Each analysis takes, per fold, the best value of one objective that the test-front solutions
reach at every value of a second objective (with the left-out objective fixed at clinical
levels), and compares the policies with a two-sided simultaneous 95% band over that axis
(band.py; corrected repeated k-fold variance, one family per panel). Above 0 / green: EAGP
significantly better; purple: FDGP significantly better.

  EMSA-FAR vs AA-time   lowest EMSA-FAR at a given AA-time, at EMSA-Se >= 60/80/95%.
                        Statistic log10(FAR_FDGP + 0.001) - log10(FAR_EAGP + 0.001) [alarms/day],
                        shown as the FAR ratio EAGP / FDGP.
                        Also swept over EMSA-Se >= 50-90% (steps of 2.5%): the longest AA-time
                        with EAGP significantly better, and the mean FAR ratio over those AA-times.
  AUC vs AA-time        area under EMSA-Se vs EMSA-FAR (clinical FAR range) using only the
                        solutions within each AA-time; difference EAGP - FDGP.
  EMSA-Se vs EMSA-FAR   highest EMSA-Se at a given EMSA-FAR, at AA-time <= 20 s, <= 30 s and <=
                        the clinical limit (90 s, the end of the detection window).
                        Difference EAGP - FDGP [percentage points].
  AA-time vs EMSA-Se    shortest AA-time at a given EMSA-Se, at EMSA-FAR <= 0.1/day, <= 1/day
                        and <= the clinical limit (10/day). Difference FDGP - EAGP [s].
  LA-Se vs LA-FAR       highest LA-Se at a given LA-FAR, other objectives free.
                        Difference EAGP - FDGP [percentage points].

Where no test-front solution of a fold meets the limits, the point is missing for that fold
(never imputed). A point is tested where both policies reach it in >= min_feasible_fraction
of the folds and in >= 3 folds together; a panel without testable points is reported as not
testable and not drawn. Outputs per analysis: <stem>.{png,pdf,txt,xlsx}.
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Sequence

import matplotlib.lines
import matplotlib.patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import band, plots, rng
from .cv import FoldId
from .pipeline import POLICIES, Pipeline

# Minimum EMSA sensitivity per panel of the EMSA-FAR vs AA-time slice
SCENARIOS = {'EMSA-Se ≥ 60%': 0.60, 'EMSA-Se ≥ 80%': 0.80, 'EMSA-Se ≥ 95%': 0.95}
LOG_OFFSET = 1e-3                   # offset of the log-FAR statistic [alarms/day], so that a FAR of 0 stays finite
FAR_GRID = np.concatenate([[0.0], np.logspace(-3, 1, 81)])   # alarms/day; 20 points per decade
SE_GRID = np.arange(50.0, 100.5, 1.0)                        # %
EAGP_BETTER_COLOR = 'tab:green'
FDGP_BETTER_COLOR = 'tab:purple'
LEGEND_FONTSIZE = 8
# Lower y-limit of the difference row, so that the legends do not cover the band
LEGEND_ROOM = {'tier3_aa_time_vs_emsa_se': -4.0, 'tier3_la_se_vs_la_far': -3.5}
SIDE_BY_SIDE = {'tier3_la_se_vs_la_far'}   # single-panel figures laid out in one row


def _context(pipeline: Pipeline):
    config = pipeline.config
    n_test = len(pipeline.participants) // config.cv.k
    rho = n_test / (len(pipeline.participants) - n_test)
    return config, config.analysis.alpha, config.analysis.min_feasible_fraction, rho


def _testable(A: np.ndarray, B: np.ndarray, min_frac: float):
    a_ok, b_ok = np.isfinite(A), np.isfinite(B)
    both = a_ok & b_ok
    return both, (np.minimum(a_ok.mean(0), b_ok.mean(0)) >= min_frac) & (both.sum(0) >= 3)


def _shade(ax, edges: np.ndarray, eagp: np.ndarray, fdgp: np.ndarray) -> None:
    for sig, color in ((eagp, EAGP_BETTER_COLOR), (fdgp, FDGP_BETTER_COLOR)):
        for j in np.flatnonzero(sig):
            ax.axvspan(edges[j], edges[j + 1], color=color, alpha=0.3, lw=0)


def _band_legend(ax, loc: str, line_label: str) -> None:
    a, b = POLICIES
    handles = [matplotlib.lines.Line2D([], [], color='k', linewidth=1.2), matplotlib.patches.Patch(color='gray', alpha=0.35),
               matplotlib.patches.Patch(color=EAGP_BETTER_COLOR, alpha=0.3), matplotlib.patches.Patch(color=FDGP_BETTER_COLOR, alpha=0.3)]
    ax.legend(handles, [line_label, 'simultaneous band', f'{b} significantly better', f'{a} significantly better'], loc=loc, fontsize=LEGEND_FONTSIZE)


def _median_iqr(ax, grid: np.ndarray, A: np.ndarray, B: np.ndarray, shown: np.ndarray, loc: str) -> None:
    with np.errstate(all='ignore'):
        for p, g, color in zip(POLICIES, (A, B), plots.COLORS):
            ax.plot(grid, np.nanmedian(g, 0) * shown, color=color, label=f'{p} (median, IQR)')
            ax.fill_between(grid, np.nanpercentile(g, 25, 0) * shown, np.nanpercentile(g, 75, 0) * shown, color=color, alpha=0.2)
    ax.grid()
    ax.legend(loc=loc, fontsize=LEGEND_FONTSIZE)


def _write(output_dir: Path, stem: str, fig, lines: List[str], rows: List[dict]) -> str:
    fig.tight_layout()
    plots.save_figure(fig, output_dir / stem)
    plt.close(fig)
    report = '\n'.join(lines)
    (output_dir / f'{stem}.txt').write_text(report, encoding='utf-8')
    pd.DataFrame(rows).to_excel(output_dir / f'{stem}.xlsx', index=False)
    return report


def _p_text(p: float, op: str = '=') -> str:
    """'p = 0.0453', or 'p < 1e-05' below the resolution 1/B of B null draws."""
    floor = 1.0 / band.BAND_DRAWS
    return f'p < {floor:g}' if p < floor else f'p {op} {p:.3g}'


def _inference(analysis: str, panel: str, statistic: str, grid: np.ndarray, unit: str, fmt: str, res: dict,
               eagp: np.ndarray, fdgp: np.ndarray, ratio: bool = False):
    """Report lines and a summary row with the complete inference of one panel: the global test
    (maximum |t| over the tested grid, its adjusted p), and per region (where EAGP / FDGP is
    significantly better, and the whole tested range) the range of the mean difference, the
    extreme limits of the simultaneous 95% CIs and the largest adjusted p. ratio: the statistic is
    log10(FAR_FDGP + o) - log10(FAR_EAGP + o); also given as the FAR ratio EAGP / FDGP."""
    a, b = POLICIES
    tested, ok = res['tested'], res['ok']
    absT = np.where(ok, np.abs(res['T']), -np.inf)
    j = int(np.argmax(absT))
    row = {'analysis': analysis, 'panel': panel, 'statistic': statistic, 'points_tested': int(tested.sum()), 'grid_points': len(grid),
           'tested_from': grid[tested][0], 'tested_to': grid[tested][-1], 'folds_per_point': band.span(res['n'][tested]),
           'critical_value': res['c'], 'max_abs_t': absT[j], 'max_abs_t_at': grid[j], 'global_p_adjusted': res['p_adj'][j]}
    lines = [f'  global test, max |t| over the {tested.sum()} tested points: |t| = {absT[j]:.2f} at {grid[j]:{fmt}}{unit}, '
             f'adjusted {_p_text(res["p_adj"][j])} (critical value c = {res["c"]:.3f})']
    for key, mask in ((f'{b} significantly better', eagp), (f'{a} significantly better', fdgp), ('all tested points', tested)):
        if not mask.any():
            continue
        m, lo, hi = res['mean'][mask], res['lower'][mask], res['upper'][mask]
        where = band.intervals(grid, mask, unit, fmt)
        row.update({f'{key}: at': where, f'{key}: mean_min': m.min(), f'{key}: mean_max': m.max(), f'{key}: ci_lowest': lo.min(),
                    f'{key}: ci_highest': hi.max(), f'{key}: p_adjusted_max': np.nanmax(res['p_adj'][mask])})
        text = f'  {key} ({where}): mean difference {m.min():+.3g} to {m.max():+.3g}, simultaneous 95% CIs within [{lo.min():+.3g}, {hi.max():+.3g}]'
        if mask is not tested:
            text += f', adjusted {_p_text(np.nanmax(res["p_adj"][mask]), "≤")}'
        if ratio:
            r_mean, r_lo, r_hi = 10.0 ** -m, 10.0 ** -hi, 10.0 ** -lo
            row.update({f'{key}: ratio_mean_min': r_mean.min(), f'{key}: ratio_mean_max': r_mean.max(),
                        f'{key}: ratio_ci_lowest': r_lo.min(), f'{key}: ratio_ci_highest': r_hi.max()})
            text += f'; as FAR ratio {b}/{a}: {r_mean.min():.3g} to {r_mean.max():.3g}, CIs within [{r_lo.min():.3g}, {r_hi.max():.3g}]'
        lines.append(text)
    row['report'] = lines
    return lines, row


# ---------------------------------------------------------------------------
# EMSA-FAR vs AA-time
# ---------------------------------------------------------------------------

def attainment_curve(front, threshold: float, times) -> np.ndarray:
    """Lowest EMSA-FAR [alarms/day] among solutions with EMSA-Se >= threshold and AA-time <= t,
    for every t in times (NaN where no solution qualifies)."""
    times = np.asarray(times, dtype=float)
    g = np.full(len(times), np.nan)
    rows = [ov for ov in front if ov['EMSA_sensitivity'] >= threshold]
    if not rows:
        return g
    x = np.array([ov['EMS_response_time'] for ov in rows])
    y = np.array([ov['EMSA_false_alarm_rate'] for ov in rows]) * 86400
    order = np.argsort(x)
    best = np.minimum.accumulate(y[order])
    idx = np.searchsorted(x[order], times, side='right') - 1
    g[idx >= 0] = best[idx[idx >= 0]]
    return g


def curves(pipeline: Pipeline, folds: Sequence[FoldId], threshold: float, times: np.ndarray):
    """Per fold (rows) and time (columns) the attainment curves of FDGP and EAGP."""
    return tuple(np.array([attainment_curve(pipeline.pareto(f, 'test', p).pareto_front, threshold, times) for f in folds])
                 for p in POLICIES)


def log_difference(gA: np.ndarray, gB: np.ndarray) -> np.ndarray:
    """log10(FAR_FDGP + offset) - log10(FAR_EAGP + offset): positive where EAGP is better; NaN
    where a policy is infeasible."""
    with np.errstate(all='ignore'):
        d = np.log10(gA + LOG_OFFSET) - np.log10(gB + LOG_OFFSET)
    return np.where(np.isfinite(gA) & np.isfinite(gB), d, np.nan)


def far_vs_aa_time(pipeline: Pipeline, folds: Sequence[FoldId], output_dir: Path, header: List[str], summary: Optional[list] = None) -> str:
    """Lowest EMSA-FAR at a given AA-time, one column per EMSA-Se level (tier3_emsa_far_vs_aa_time.*).

    Top row: attainment curves of both policies (median, IQR). Bottom row: the band for the FAR
    ratio EAGP / FDGP (geometric mean over folds, with the 0.001/day offset of the statistic);
    1 is parity, below 1 EAGP lower."""
    a, b = POLICIES
    config, alpha, min_frac, rho = _context(pipeline)
    t_grid = np.linspace(config.simulation.alarm_margin[0], config.simulation.alarm_margin[1], config.analysis.attainment_grid_points)
    step = config.analysis.band_step_s
    band_grid = np.arange(config.analysis.band_range_s[0], config.analysis.band_range_s[1] + step / 2, step)
    stem = 'tier3_emsa_far_vs_aa_time'

    lines = ['# Tier 3: EMSA-FAR at a given AA-time'] + header[1:] + [
        f'Statistic: log10(EMSA-FAR_{a} + {LOG_OFFSET:g}) − log10(EMSA-FAR_{b} + {LOG_OFFSET:g}) [alarms/day] at each AA-time, '
        f'positive where {b} is better. The figure shows the equivalent ratio (EMSA-FAR_{b} + {LOG_OFFSET:g}) / (EMSA-FAR_{a} + {LOG_OFFSET:g}) '
        f'(geometric mean over folds), 1 = parity, below 1 = {b} lower; the y-axis is cut at 2.',
        f'Two-sided simultaneous {1 - alpha:.0%} band (single-step max |t|, corrected repeated k-fold variance) '
        f'over {band_grid[0]:g}–{band_grid[-1]:g} s in steps of {step:g} s, one per EMSA-Se level.',
        f'Grid points are tested where both policies are feasible in ≥ {min_frac:.0%} of the folds and in ≥ 3 folds together.', '']

    data = {}
    for scenario, threshold in SCENARIOS.items():
        gA, gB = curves(pipeline, folds, threshold, band_grid)
        both, testable = _testable(gA, gB, min_frac)
        data[scenario] = (threshold, gA, gB, both, testable)
    plotted = [s for s, d in data.items() if d[4].any()]

    fig, axs = plt.subplots(2, len(plotted), sharex=True, sharey='row', squeeze=False, figsize=(4.5 * len(plotted), 5.0))
    rows = []
    edges = np.append(band_grid - step / 2, band_grid[-1] + step / 2)
    for scenario, (threshold, gA, gB, both, testable) in data.items():
        lines.append(f'## {scenario}')
        if not testable.any():
            lines += ['  not testable (too few folds feasible for both policies); not drawn in the figure', '']
            if summary is not None:
                summary.append({'analysis': 'EMSA-FAR vs AA-time', 'panel': scenario, 'note': 'not testable (too few folds feasible for both policies)'})
            continue
        col = plotted.index(scenario)
        top, bottom = axs[0, col], axs[1, col]
        gA_plot, gB_plot = curves(pipeline, folds, threshold, t_grid)
        feasA, feasB = np.isfinite(gA_plot), np.isfinite(gB_plot)
        shown = np.where((np.minimum(feasA.mean(0), feasB.mean(0)) >= min_frac) & ((feasA & feasB).sum(0) >= 2), 1.0, np.nan)
        _median_iqr(top, t_grid, gA_plot, gB_plot, shown, 'upper right')
        top.set_yscale('symlog', linthresh=1e-3, linscale=0.5)
        top.set(title=scenario, ylim=(-2e-4, 12))

        res = band.simultaneous_band(np.where(both, log_difference(gA, gB), 0.0), both, testable, rho,
                                     rng.generator(config.seed.base_seed, 'band', int(round(threshold * 100))), 1 - alpha)
        tested = res['tested']
        eagp, fdgp = tested & (res['lower'] > 0), tested & (res['upper'] < 0)
        # The statistic is log10((FAR_a + o) / (FAR_b + o)); shown as the ratio (FAR_b + o) / (FAR_a + o) = 10**(-x)
        ratio = {'mean': 10.0 ** -res['mean'], 'low': 10.0 ** -res['upper'], 'high': 10.0 ** -res['lower']}
        _shade(bottom, edges, eagp, fdgp)
        bottom.axhline(1, color='k', linewidth=0.8)
        bottom.fill_between(band_grid, ratio['low'], ratio['high'], where=tested, color='gray', alpha=0.35, lw=0)
        bottom.plot(band_grid[tested], ratio['mean'][tested], color='k', linewidth=1.2)
        bottom.set_ylim(0, 2)
        bottom.grid()
        # Bottom-left panel: the mean ratio runs through the lower right, the space above the band is free
        _band_legend(bottom, 'upper left' if col == 0 else 'lower right', 'mean ratio')
        lines += [f'  {tested.sum()} grid points over {band_grid[tested][0]:g}–{band_grid[tested][-1]:g} s, {band.span(res["n"][tested])} folds per point, '
                  f'critical value c = {res["c"]:.3f}',
                  f'  {b} significantly better at: {band.intervals(band_grid, eagp, none="no AA-time")}',
                  f'  {a} significantly better at: {band.intervals(band_grid, fdgp, none="no AA-time")}']
        inference, row = _inference('EMSA-FAR vs AA-time', scenario, f'log10(FAR_{a} + {LOG_OFFSET:g}) − log10(FAR_{b} + {LOG_OFFSET:g}) [alarms/day]',
                                    band_grid, ' s', 'g', res, eagp, fdgp, ratio=True)
        lines += inference + ['']
        if summary is not None:
            summary.append(row)
        for j, t in enumerate(band_grid):
            rows.append({'scenario': scenario, 't_s': t, 'n_folds': int(res['n'][j]), 'tested': bool(tested[j]),
                         'mean_difference': res['mean'][j], 'se': res['se'][j], 't': res['T'][j], 'band_low': res['lower'][j],
                         'band_high': res['upper'][j], 'critical_value': res['c'], 'p_adjusted': res['p_adj'][j],
                         f'{b}_significantly_better': bool(eagp[j]), f'{a}_significantly_better': bool(fdgp[j]),
                         'far_ratio_mean': ratio['mean'][j], 'far_ratio_band_low': ratio['low'][j], 'far_ratio_band_high': ratio['high'][j]})

    axs[0, 0].set_ylabel('EMSA-FAR [alarms/day]')
    axs[1, 0].set_ylabel(f'EMSA-FAR ratio {b} / {a}')
    for ax in axs.ravel():
        ax.set_xlim(0, max(65.0, float(config.analysis.band_range_s[1]) + 2.0))
    for ax in axs[-1]:
        ax.set_xlabel('AA-time [s]')
    return _write(output_dir, stem, fig, lines, rows)


SE_CONSTRAINTS = np.round(np.arange(0.50, 0.9001, 0.025), 4)   # EMSA-Se levels of the constraint sweep (rounded: exact levels matter)
SE_COMPARISONS = ((0.80, 0.60), (0.85, 0.60))                    # (higher, reference) EMSA-Se levels of the ratio comparison
SAME_FOLDS_KEY = 5000                                             # seed-key offsets of the same-folds sweep and the comparison
COMPARISON_KEY = 9000
SAME_FOLDS_COLOR = 'tab:red'


def _band_key(threshold: float) -> int:
    """Seed key of the band at an EMSA-Se level: the percentage for whole percentages (the keys of
    the main figure, so its levels reproduce exactly), otherwise per mille."""
    pct = threshold * 100
    return int(round(pct)) if abs(pct - round(pct)) < 1e-9 else int(round(threshold * 1000))


def _sweep(pipeline: Pipeline, folds: Sequence[FoldId], band_grid: np.ndarray, key_offset: int):
    """The band of far_vs_aa_time at every level of SE_CONSTRAINTS: (table rows, report lines)."""
    a, b = POLICIES
    config, alpha, min_frac, rho = _context(pipeline)
    rows, lines = [], []
    for threshold in SE_CONSTRAINTS:
        gA, gB = curves(pipeline, folds, threshold, band_grid)
        both, testable = _testable(gA, gB, min_frac)
        reach = int(both[:, -1].sum())   # folds in which both policies reach the level at all (curves are monotone in t)
        row = {'emsa_se_min_pct': threshold * 100, 'folds_reaching_level': reach}
        if not testable.any():
            lines.append(f'{threshold:.1%} | {reach} | not testable')
            rows.append({**row, 'note': 'not testable'})
            continue
        key = _band_key(threshold) if key_offset == 0 else key_offset + int(round(threshold * 1000))
        res = band.simultaneous_band(np.where(both, log_difference(gA, gB), 0.0), both, testable, rho,
                                     rng.generator(config.seed.base_seed, 'band', key), 1 - alpha)
        tested = res['tested']
        eagp, fdgp = tested & (res['lower'] > 0), tested & (res['upper'] < 0)
        absT = np.where(res['ok'], np.abs(res['T']), -np.inf)
        j = int(np.argmax(absT))
        row.update({'tested_from_s': band_grid[tested][0], 'tested_to_s': band_grid[tested][-1], 'folds_per_point': band.span(res['n'][tested]),
                    'critical_value': res['c'], 'max_abs_t': absT[j], 'global_p_adjusted': res['p_adj'][j],
                    f'{b}_significantly_better_at': band.intervals(band_grid, eagp, none='no AA-time'),
                    f'{a}_significantly_better_at': band.intervals(band_grid, fdgp, none='no AA-time')})
        text = (f'{threshold:.1%} | {reach} | {band_grid[tested][0]:g}–{band_grid[tested][-1]:g} s | {band.span(res["n"][tested])} | {res["c"]:.2f} | '
                f'{_p_text(res["p_adj"][j])} | {row[f"{b}_significantly_better_at"]} | ')
        if eagp.any():
            m = res['mean'][eagp]
            row.update({'upper_bound_s': band_grid[eagp][-1], 'folds_at_upper_bound': int(res['n'][eagp][-1]), 'mean_ratio': 10.0 ** -m.mean(),
                        'ratio_ci_lowest': 10.0 ** -res['upper'][eagp].max(), 'ratio_ci_highest': 10.0 ** -res['lower'][eagp].min(),
                        'pointwise_mean_ratio_min': 10.0 ** -m.max(), 'pointwise_mean_ratio_max': 10.0 ** -m.min()})
            text += f'{row["upper_bound_s"]:g} s ({row["folds_at_upper_bound"]} folds) | {row["mean_ratio"]:.2f} [{row["ratio_ci_lowest"]:.2f}, {row["ratio_ci_highest"]:.2f}]'
        else:
            text += '— | —'
        lines.append(text + f' | {row[f"{a}_significantly_better_at"]}')
        rows.append(row)
    return rows, lines


def far_vs_aa_time_by_se(pipeline: Pipeline, folds: Sequence[FoldId], output_dir: Path, header: List[str]) -> str:
    """How EAGP's EMSA-FAR advantage depends on the EMSA-Se constraint (tier3_emsa_far_vs_aa_time_by_se.*).

    For every EMSA-Se level in SE_CONSTRAINTS the band of far_vs_aa_time (same statistic, grid, rule
    and two-sided procedure; one family per level). Top: the upper AA-time bound of the range where
    EAGP is significantly better. Bottom: the geometric mean FAR ratio EAGP / FDGP over that range,
    shaded with the range of the pointwise mean ratio over those AA-times (the report and table also
    give the range of the simultaneous 95% CI limits).

    Fewer folds reach the higher levels, so a shorter range can reflect less power. Two checks: the
    number of folds per level, and the same sweep on only the folds in which both policies reach the
    highest testable level (same folds at every level; drawn in red)."""
    a, b = POLICIES
    config, alpha, min_frac, rho = _context(pipeline)
    step = config.analysis.band_step_s
    band_grid = np.arange(config.analysis.band_range_s[0], config.analysis.band_range_s[1] + step / 2, step)
    stem = 'tier3_emsa_far_vs_aa_time_by_se'
    columns = (f'EMSA-Se | folds reaching the level | tested AA-times | folds per point | c | global p | {b} significantly better at | '
               f'upper bound (folds there) | mean ratio [CI range] | {a} significantly better at')
    rows, sweep_lines = _sweep(pipeline, folds, band_grid, 0)

    # Same folds at every level: those in which both policies reach the highest testable level
    top_level = max(r['emsa_se_min_pct'] for r in rows if 'note' not in r) / 100
    gA, gB = curves(pipeline, folds, top_level, band_grid[-1:])
    same = [f for f, ok in zip(folds, np.isfinite(gA[:, 0]) & np.isfinite(gB[:, 0])) if ok]
    same_rows, same_lines = _sweep(pipeline, same, band_grid, SAME_FOLDS_KEY)

    lines = ['# Tier 3: EMSA-FAR vs AA-time, dependence on the EMSA-Se constraint'] + header[1:] + [
        f'Per EMSA-Se level: the band of tier3_emsa_far_vs_aa_time (log10(EMSA-FAR_{a} + {LOG_OFFSET:g}) − log10(EMSA-FAR_{b} + {LOG_OFFSET:g}), '
        f'two-sided simultaneous {1 - alpha:.0%} band over {band_grid[0]:g}–{band_grid[-1]:g} s in steps of {step:g} s, one family per level).',
        f'Upper bound: the longest AA-time at which {b} is significantly better. Mean ratio: geometric mean FAR ratio {b}/{a} over the '
        f'AA-times where {b} is significantly better (10^−mean of the mean differences there); CIs: lowest and highest simultaneous 95% '
        f'CI limit in that range. Folds reaching the level: folds in which both policies reach the EMSA-Se level at some AA-time.',
        'Descriptive across levels: fewer folds reach the higher levels, so a shorter range can reflect less power.', '',
        f'## All {len(folds)} folds', columns] + sweep_lines + [
        '', f'## Same folds at every level: the {len(same)} folds in which both policies reach EMSA-Se ≥ {top_level:.1%}', columns] + same_lines
    table = pd.DataFrame(rows)
    same_table = pd.DataFrame(same_rows)

    fig, axs = plt.subplots(2, 1, sharex=True, squeeze=False, figsize=(4.5, 5.0))
    top, bottom = axs[0, 0], axs[1, 0]
    for t, color, style, label in ((table, 'k', 'o-', f'all folds ({len(folds)})'), (same_table, SAME_FOLDS_COLOR, 's--', f'same {len(same)} folds')):
        x = t['emsa_se_min_pct'].to_numpy(float)
        if 'upper_bound_s' in t:
            top.plot(x, t['upper_bound_s'].to_numpy(float), style, color=color, markersize=4, label=label)
        if 'mean_ratio' in t:
            if t is table:
                # Shaded: how much the pointwise mean ratio varies over those AA-times. Not the CI range: the significant
                # range ends where the band reaches 1, so the upper CI limit there is ~1 by construction.
                bottom.fill_between(x, t['pointwise_mean_ratio_min'].to_numpy(float), t['pointwise_mean_ratio_max'].to_numpy(float),
                                    color='gray', alpha=0.35, lw=0, label='range over AA-time (all folds)')
            bottom.plot(x, t['mean_ratio'].to_numpy(float), style, color=color, markersize=4, label=f'mean ratio, {label}')
    top.set(ylabel='AA-time [s]', title=f'Longest AA-time with {b} significantly better')
    top.set_ylim(bottom=0)
    top.grid()
    top.legend(loc='lower left', fontsize=LEGEND_FONTSIZE)
    bottom.axhline(1, color='k', linewidth=0.8)
    bottom.set(xlabel='EMSA-Se constraint [%, ≥]', ylabel=f'EMSA-FAR ratio {b} / {a}', ylim=(0, 1.2),
               title=f'Over the AA-times with {b} significantly better')
    bottom.grid()
    bottom.legend(loc='upper left', fontsize=LEGEND_FONTSIZE)
    out_rows = [{'folds': 'all', **r} for r in rows] + [{'folds': f'same {len(same)}', **r} for r in same_rows]
    return _write(output_dir, stem, fig, lines, out_rows)


def far_ratio_se_comparison(pipeline: Pipeline, folds: Sequence[FoldId], output_dir: Path, header: List[str]) -> str:
    """Is EAGP's EMSA-FAR advantage smaller at a higher EMSA-Se constraint? (tier3_emsa_far_vs_aa_time_se_comparison.*)

    Per fold and AA-time: the log FAR ratio statistic at the reference level minus that at the higher
    level, d = d_ref − d_high (positive: the advantage is smaller at the higher level), over the folds
    in which both policies reach both levels. Two-sided simultaneous band over AA-time as in
    far_vs_aa_time, one family per comparison. Shown as the ratio of ratios
    (FAR ratio EAGP/FDGP at the higher level) / (at the reference level) = 10^d; 1 = equal advantage."""
    a, b = POLICIES
    config, alpha, min_frac, rho = _context(pipeline)
    step = config.analysis.band_step_s
    band_grid = np.arange(config.analysis.band_range_s[0], config.analysis.band_range_s[1] + step / 2, step)
    stem = 'tier3_emsa_far_vs_aa_time_se_comparison'
    lines = ['# Tier 3: EAGP\'s EMSA-FAR advantage at a higher vs a reference EMSA-Se constraint'] + header[1:] + [
        f'Statistic per fold and AA-time: d = d_ref − d_high, with d_level = log10(EMSA-FAR_{a} + {LOG_OFFSET:g}) − log10(EMSA-FAR_{b} + {LOG_OFFSET:g}) '
        f'at that EMSA-Se constraint; positive = {b}\'s advantage smaller at the higher constraint. Folds where both policies reach both levels.',
        f'Two-sided simultaneous {1 - alpha:.0%} band (single-step max |t|, corrected repeated k-fold variance) over {band_grid[0]:g}–{band_grid[-1]:g} s, '
        'one family per comparison. Shown as the ratio of ratios 10^d (FAR ratio at the higher level / at the reference level); 1 = equal advantage.', '']
    smaller, larger = 'tab:red', EAGP_BETTER_COLOR
    fig, axs = plt.subplots(1, len(SE_COMPARISONS), sharey=True, squeeze=False, figsize=(4.5 * len(SE_COMPARISONS), 2.75))
    rows = []
    edges = np.append(band_grid - step / 2, band_grid[-1] + step / 2)
    for col, (high, ref) in enumerate(SE_COMPARISONS):
        d_ref = log_difference(*curves(pipeline, folds, ref, band_grid))
        d_high = log_difference(*curves(pipeline, folds, high, band_grid))
        avail = np.isfinite(d_ref) & np.isfinite(d_high)
        testable = (avail.mean(0) >= min_frac) & (avail.sum(0) >= 3)
        d = np.where(avail, d_ref - d_high, 0.0)
        res = band.simultaneous_band(d, avail, testable, rho, rng.generator(config.seed.base_seed, 'band', COMPARISON_KEY + int(round(high * 1000))),
                                     1 - alpha)
        tested = res['tested']
        sm, lg = tested & (res['lower'] > 0), tested & (res['upper'] < 0)
        title = f'EMSA-Se ≥ {high:.0%} vs ≥ {ref:.0%}'
        lines.append(f'## {title}')
        ax = axs[0, col]
        if tested.any():
            inference, _ = _inference('ratio comparison', title, 'd_ref − d_high', band_grid, ' s', 'g', res, sm, lg, ratio=False)
            lines += [f'  {tested.sum()} grid points over {band_grid[tested][0]:g}–{band_grid[tested][-1]:g} s, {band.span(res["n"][tested])} folds per point',
                      f'  advantage significantly smaller at the higher level at: {band.intervals(band_grid, sm, none="no AA-time")}',
                      f'  advantage significantly larger at the higher level at: {band.intervals(band_grid, lg, none="no AA-time")}']
            lines += [ln.replace(f'{b} significantly better', 'smaller at higher level').replace(f'{a} significantly better', 'larger at higher level')
                      for ln in inference]
            r = {'mean': 10.0 ** res['mean'], 'low': 10.0 ** res['lower'], 'high': 10.0 ** res['upper']}
            lines.append(f'  as ratio of ratios over the tested AA-times: mean {r["mean"][tested].min():.2f} to {r["mean"][tested].max():.2f}, '
                         f'CIs within [{r["low"][tested].min():.2f}, {r["high"][tested].max():.2f}]')
            for sig, color in ((sm, smaller), (lg, larger)):
                for j in np.flatnonzero(sig):
                    ax.axvspan(edges[j], edges[j + 1], color=color, alpha=0.3, lw=0)
            ax.fill_between(band_grid, r['low'], r['high'], where=tested, color='gray', alpha=0.35, lw=0)
            ax.plot(band_grid[tested], r['mean'][tested], color='k', linewidth=1.2)
            for j, t in enumerate(band_grid):
                rows.append({'comparison': title, 't_s': t, 'n_folds': int(res['n'][j]), 'tested': bool(tested[j]), 'mean_d': res['mean'][j],
                             'se': res['se'][j], 't': res['T'][j], 'band_low': res['lower'][j], 'band_high': res['upper'][j],
                             'critical_value': res['c'], 'p_adjusted': res['p_adj'][j], 'ratio_of_ratios_mean': r['mean'][j],
                             'ratio_of_ratios_low': r['low'][j], 'ratio_of_ratios_high': r['high'][j],
                             'advantage_smaller_at_higher_level': bool(sm[j]), 'advantage_larger_at_higher_level': bool(lg[j])})
        else:
            lines.append('  not testable')
        lines.append('')
        ax.axhline(1, color='k', linewidth=0.8)
        ax.set(title=title, xlabel='AA-time [s]', ylim=(0, 3), xlim=(0, max(65.0, float(config.analysis.band_range_s[1]) + 2.0)))
        ax.grid()
        handles = [matplotlib.lines.Line2D([], [], color='k', linewidth=1.2), matplotlib.patches.Patch(color='gray', alpha=0.35),
                   matplotlib.patches.Patch(color=smaller, alpha=0.3), matplotlib.patches.Patch(color=larger, alpha=0.3)]
        ax.legend(handles, ['mean ratio of ratios', 'simultaneous band', f'{b} advantage significantly smaller', f'{b} advantage significantly larger'],
                  loc='upper left', fontsize=LEGEND_FONTSIZE)
    axs[0, 0].set_ylabel('FAR ratio, higher / reference')
    return _write(output_dir, stem, fig, lines, rows)


# ---------------------------------------------------------------------------
# Area under EMSA-Se vs EMSA-FAR, as a function of the AA-time
# ---------------------------------------------------------------------------

def auc_curve(front, times: np.ndarray, far_floor: float, far_nadir_per_day: float) -> np.ndarray:
    """For every AA-time t: the area under the highest EMSA-Se reachable at each EMSA-FAR level
    among the solutions with AA-time <= t. FAR is on the axis of the indicator space,
    log10(FAR/day + floor), from FAR = 0 (clinical ideal) to the clinical nadir, scaled to [0, 1];
    the area is therefore the 2-D hypervolume in the (EMSA-Se, EMSA-FAR) plane (between 0 and 1)."""
    lo, hi = np.log10(far_floor), np.log10(far_nadir_per_day + far_floor)
    se = np.array([ov['EMSA_sensitivity'] for ov in front], dtype=float)
    far = np.array([ov['EMSA_false_alarm_rate'] for ov in front], dtype=float) * 86400.0
    aa = np.array([ov['EMS_response_time'] for ov in front], dtype=float)
    x = np.clip((np.log10(far + far_floor) - lo) / (hi - lo), 0.0, 1.0)
    order = np.argsort(x, kind='stable')
    x, se, aa = x[order], se[order], aa[order]
    width = np.diff(np.append(x, 1.0))
    return np.array([np.sum(np.maximum.accumulate(np.where(aa <= t, se, 0.0)) * width) for t in np.asarray(times, dtype=float)])


def auc_vs_aa_time(pipeline: Pipeline, folds: Sequence[FoldId], output_dir: Path, header: List[str], summary: Optional[list] = None) -> str:
    """AUC of EMSA-Se vs EMSA-FAR at a given AA-time (tier3_emsa_auc_vs_aa_time.*). All folds are
    available at every AA-time (an empty set has AUC 0), so no sensitivity threshold is needed."""
    a, b = POLICIES
    config, alpha, _, rho = _context(pipeline)
    step = config.analysis.band_step_s
    grid = np.arange(config.analysis.band_range_s[0], config.analysis.band_range_s[1] + step / 2, step)
    floor = config.objectives.far_floor_per_day
    nadir = config.objectives.clinical_nadir['EMSA_false_alarm_rate'] * 86400.0

    A = np.array([auc_curve(pipeline.pareto(f, 'test', a).pareto_front, grid, floor, nadir) for f in folds])
    B = np.array([auc_curve(pipeline.pareto(f, 'test', b).pareto_front, grid, floor, nadir) for f in folds])
    d = B - A
    avail = np.ones_like(d, dtype=bool)
    res = band.simultaneous_band(d, avail, avail.any(0), rho, rng.generator(config.seed.base_seed, 'band', 100), 1 - alpha)
    tested = res['tested']
    eagp, fdgp = tested & (res['lower'] > 0), tested & (res['upper'] < 0)
    with np.errstate(all='ignore'):
        qa, qb = (np.percentile(x, [25, 50, 75], axis=0) for x in (A, B))

    fig, axs = plt.subplots(2, 1, sharex=True, squeeze=False, figsize=(4.5, 5.0))
    top, bottom = axs[0, 0], axs[1, 0]
    _median_iqr(top, grid, A, B, np.ones(len(grid)), 'lower right')
    top.set(title='Area under EMSA-Se vs EMSA-FAR', ylabel='AUC', ylim=(0, 1))
    _shade(bottom, np.append(grid - step / 2, grid[-1] + step / 2), eagp, fdgp)
    bottom.axhline(0, color='k', linewidth=0.8)
    bottom.fill_between(grid, res['lower'], res['upper'], where=tested, color='gray', alpha=0.35, lw=0)
    bottom.plot(grid[tested], res['mean'][tested], color='k', linewidth=1.2)
    bottom.set(xlabel='AA-time [s]', ylabel=f'AUC difference {b} − {a}')
    bottom.grid()
    _band_legend(bottom, 'upper right', 'mean difference')
    top.set_xlim(0, max(65.0, float(config.analysis.band_range_s[1]) + 2.0))

    lines = ['# Tier 3: AUC of EMSA-Se vs EMSA-FAR at a given AA-time'] + header[1:] + [
        f'AUC of the highest EMSA-Se reachable at each EMSA-FAR level among test-front solutions with AA-time ≤ t; FAR axis '
        f'log10(FAR/day + {floor:g}) from 0 to {nadir:g}/day (clinical box), scaled to [0, 1].',
        f'Paired difference {b} − {a} per fold; two-sided simultaneous {1 - alpha:.0%} band (single-step max |t|, corrected '
        f'repeated k-fold variance) over {grid[0]:g}–{grid[-1]:g} s in steps of {step:g} s; all {len(folds)} folds at every AA-time.',
        f'Critical value c = {res["c"]:.3f}',
        f'{b} significantly better at: {band.intervals(grid, eagp, none="no AA-time")}',
        f'{a} significantly better at: {band.intervals(grid, fdgp, none="no AA-time")}']
    inference, row = _inference('AUC vs AA-time', 'AUC of EMSA-Se vs EMSA-FAR', f'AUC_{b} − AUC_{a}', grid, ' s', 'g', res, eagp, fdgp)
    lines += inference + [
        '', f'AA-time [s]: median AUC {a} / {b}, mean difference [simultaneous band], folds with {b} higher']
    for t in (10, 12, 15, 20, 25, 30, 40, 50, 60, 90):
        j = int(np.argmin(np.abs(grid - t)))
        if abs(grid[j] - t) <= step:
            lines.append(f'  {grid[j]:5.1f}: {qa[1][j]:.3f} / {qb[1][j]:.3f}, {res["mean"][j]:+.4f} [{res["lower"][j]:+.4f}, {res["upper"][j]:+.4f}], '
                         f'{int((d[:, j] > 0).sum())}/{len(folds)}')
    rows = [{'t_s': grid[j], f'auc_{a}_median': qa[1][j], f'auc_{a}_q25': qa[0][j], f'auc_{a}_q75': qa[2][j],
             f'auc_{b}_median': qb[1][j], f'auc_{b}_q25': qb[0][j], f'auc_{b}_q75': qb[2][j], 'n_folds': int(res['n'][j]),
             'mean_difference': res['mean'][j], 'se': res['se'][j], 't': res['T'][j], 'band_low': res['lower'][j],
             'band_high': res['upper'][j], 'critical_value': res['c'], 'p_adjusted': res['p_adj'][j],
             f'{b}_significantly_better': bool(eagp[j]), f'{a}_significantly_better': bool(fdgp[j])} for j in range(len(grid))]
    if summary is not None:
        summary.append(row)
    return _write(output_dir, 'tier3_emsa_auc_vs_aa_time', fig, lines, rows)


# ---------------------------------------------------------------------------
# EMSA-Se vs EMSA-FAR, AA-time vs EMSA-Se, LA-Se vs LA-FAR
# ---------------------------------------------------------------------------

def _objectives(front):
    """EMSA-Se [%], EMSA-FAR [alarms/day], AA-time [s] of all solutions."""
    se = np.array([ov['EMSA_sensitivity'] for ov in front], dtype=float) * 100.0
    far = np.array([ov['EMSA_false_alarm_rate'] for ov in front], dtype=float) * 86400.0
    aa = np.array([ov['EMS_response_time'] for ov in front], dtype=float)
    return se, far, aa


def detection_at_far(front, grid: np.ndarray, aa_limit: Optional[float] = None) -> np.ndarray:
    """Highest EMSA-Se [%] among solutions with EMSA-FAR <= x [alarms/day] (and AA-time <=
    aa_limit [s]), for every x in grid; NaN where no solution qualifies."""
    out = np.full(len(grid), np.nan)
    se, far, aa = _objectives(front)
    keep = aa <= aa_limit if aa_limit is not None else np.ones(len(se), bool)
    if not keep.any():
        return out
    se, far = se[keep], far[keep]
    order = np.argsort(far, kind='stable')
    best = np.maximum.accumulate(se[order])
    idx = np.searchsorted(far[order], grid, side='right') - 1
    out[idx >= 0] = best[idx[idx >= 0]]
    return out


def aa_time_at_se(front, grid: np.ndarray, far_limit: Optional[float] = None) -> np.ndarray:
    """Shortest AA-time [s] among solutions with EMSA-Se >= x [%] (and EMSA-FAR <= far_limit
    [alarms/day]), for every x in grid; NaN where no solution qualifies."""
    out = np.full(len(grid), np.nan)
    se, far, aa = _objectives(front)
    keep = far <= far_limit if far_limit is not None else np.ones(len(se), bool)
    if not keep.any():
        return out
    se, aa = se[keep], aa[keep]
    order = np.argsort(-se, kind='stable')
    best = np.minimum.accumulate(aa[order])
    idx = np.searchsorted(-se[order], -grid, side='right') - 1
    out[idx >= 0] = best[idx[idx >= 0]]
    return out


def la_detection_at_far(front, grid: np.ndarray, limit: Optional[float] = None) -> np.ndarray:
    """Highest LA-Se [%] among solutions with LA-FAR <= x [alarms/day]; NaN where none qualifies."""
    renamed = [{'EMSA_sensitivity': ov['LA_sensitivity'], 'EMSA_false_alarm_rate': ov['LA_false_alarm_rate'],
                'EMS_response_time': 0.0} for ov in front]
    return detection_at_far(renamed, grid)


# Per slice: file stem, title, curve function, grid, sign (+1: EAGP - FDGP, -1: FDGP - EAGP), axis labels,
# difference label, legend positions (top, bottom), and the panels: (band seed key, title, limit). A title None
# means the clinical limit of the optimisation problem on the objective named in place of the limit.
SLICES = [
    ('tier3_emsa_se_vs_emsa_far', 'EMSA-Se at a given EMSA-FAR', detection_at_far, FAR_GRID, +1,
     'EMSA-FAR [alarms/day]', 'EMSA-Se [%]', 'EMSA-Se difference [%-points]\nabove 0: EAGP detects more', ('lower right', 'lower right'),
     [(21, 'AA-time ≤ 20 s', 20.0), (22, 'AA-time ≤ 30 s', 30.0), (1, None, 'EMS_response_time')]),
    ('tier3_aa_time_vs_emsa_se', 'AA-time at a given EMSA-Se', aa_time_at_se, SE_GRID, -1,
     'EMSA-Se [%]', 'AA-time [s]', 'AA-time difference [s]\nabove 0: EAGP alerts earlier', ('upper left', 'lower left'),
     [(31, 'EMSA-FAR ≤ 0.1/day', 0.1), (32, 'EMSA-FAR ≤ 1/day', 1.0), (2, None, 'EMSA_false_alarm_rate')]),
    ('tier3_la_se_vs_la_far', 'LA-Se at a given LA-FAR', la_detection_at_far, FAR_GRID, +1,
     'LA-FAR [alarms/day]', 'LA-Se [%]', 'LA-Se difference [%-points]\nabove 0: EAGP detects more', ('lower right', 'lower left'),
     [(3, 'LA-Se vs LA-FAR', None)]),
]


def _edges(grid: np.ndarray, far_axis: bool) -> np.ndarray:
    """Cell edges around the grid points, for the shading (geometric midpoints on the FAR axis)."""
    if far_axis:
        mid = np.sqrt(grid[:-1] * grid[1:])
        mid[0] = grid[1] / 2
    else:
        mid = (grid[:-1] + grid[1:]) / 2
    return np.concatenate([[grid[0] - (mid[0] - grid[0])], mid, [grid[-1] + (grid[-1] - mid[-1])]])


def _clinical_limit(config, objective: str):
    """The limit of the optimisation problem on an objective, in display units, and its panel title."""
    if objective == 'EMSA_false_alarm_rate':
        limit = config.objectives.clinical_nadir[objective] * 86400.0
        return limit, f'EMSA-FAR ≤ {limit:g}/day'
    # The AA-time nadir is the window end + 1 s, the value of 'never alerted' (those solutions are dropped)
    limit = float(config.simulation.alarm_margin[1])
    return limit, f'AA-time ≤ {limit:g} s'


def other_slices(pipeline: Pipeline, folds: Sequence[FoldId], output_dir: Path, header: List[str], summary: Optional[list] = None) -> str:
    """EMSA-Se vs EMSA-FAR, AA-time vs EMSA-Se and LA-Se vs LA-FAR: figure, report and table each."""
    a, b = POLICIES
    config, alpha, min_frac, rho = _context(pipeline)
    fronts = {p: [pipeline.pareto(f, 'test', p).pareto_front for f in folds] for p in POLICIES}

    reports = []
    for stem, title, curve, grid, sign, xlabel, ylabel, dlabel, (top_loc, bottom_loc), panels in SLICES:
        far_axis = grid is FAR_GRID
        unit, fmt = (' alarms/day', '.2g') if far_axis else ('%', 'g')
        diff = f'{b} − {a}' if sign > 0 else f'{a} − {b}'
        lines = [f'# Tier 3: {title}'] + header[1:] + [
            f'Per fold: the {"highest" if sign > 0 else "shortest"} {ylabel.split(" [")[0]} among the test-front solutions that meet the panel\'s limit, '
            f'at each {xlabel.split(" [")[0]}; difference {diff}, above 0 = {b} better. Missing where no solution qualifies (never imputed).',
            f'Two-sided simultaneous {1 - alpha:.0%} band (single-step max |t|, corrected repeated k-fold variance), one per panel. '
            f'Points are tested where both policies reach them in ≥ {min_frac:.0%} of the folds and in ≥ 3 folds together.', '']
        rows, drawn = [], []
        for key, panel, limit in panels:
            if panel is None:
                limit, panel = _clinical_limit(config, limit)
            A, B = (np.array([curve(f, grid, limit) for f in fronts[p]]) for p in POLICIES)
            both, testable = _testable(A, B, min_frac)
            with np.errstate(all='ignore'):
                d = np.where(both, sign * (B - A), np.nan)
            res = band.simultaneous_band(np.nan_to_num(d), both, testable, rho, rng.generator(config.seed.base_seed, 'plane_band', key),
                                         1 - alpha)
            tested = res['tested']
            eagp, fdgp = tested & (res['lower'] > 0), tested & (res['upper'] < 0)
            lines.append(f'## {panel}')
            if not tested.any():
                lines += ['  not testable (too few folds reach it with both policies); not drawn in the figure', '']
                if summary is not None:
                    summary.append({'analysis': title, 'panel': panel, 'note': 'not testable (too few folds reach it with both policies)'})
                continue
            drawn.append((panel, A, B, res, eagp, fdgp))
            lines += [f'  {tested.sum()} of {len(grid)} points tested ({band.span(res["n"][tested])} folds per point), critical value c = {res["c"]:.3f}',
                      f'  {b} significantly better at: {band.intervals(grid, eagp, unit, fmt)}',
                      f'  {a} significantly better at: {band.intervals(grid, fdgp, unit, fmt)}']
            inference, row = _inference(title, panel, f'{diff} [{"percentage points" if sign > 0 else "s"}]', grid, unit, fmt, res, eagp, fdgp)
            lines += inference
            if summary is not None:
                summary.append(row)
            lines += [f'  {xlabel}: median {a} / {b}, mean difference [simultaneous band], folds where {b} / {a} is better / tied']
            for x in ((0, 0.001, 0.01, 0.1, 1, 10) if far_axis else (50, 60, 70, 80, 85, 90)):
                j = int(np.argmin(np.abs(grid - x)))
                if tested[j]:
                    dj = d[:, j][np.isfinite(d[:, j])]
                    lines.append(f'  {grid[j]:{fmt}}{unit}: {np.nanmedian(A[:, j]):.1f} / {np.nanmedian(B[:, j]):.1f}, {res["mean"][j]:+.2f} '
                                 f'[{res["lower"][j]:+.2f}, {res["upper"][j]:+.2f}], {int((dj > 0).sum())} / {int((dj < 0).sum())} / {int((dj == 0).sum())}')
            lines.append('')
            for j, x in enumerate(grid):
                dj = d[:, j][np.isfinite(d[:, j])]
                with np.errstate(all='ignore'):
                    rows.append({'panel': panel, xlabel: x, 'n_folds': int(res['n'][j]), 'tested': bool(tested[j]),
                                 f'median_{a}': np.nanmedian(A[:, j]), f'median_{b}': np.nanmedian(B[:, j]),
                                 'mean_difference': res['mean'][j], 'se': res['se'][j], 't': res['T'][j], 'band_low': res['lower'][j],
                                 'band_high': res['upper'][j], 'critical_value': res['c'], 'p_adjusted': res['p_adj'][j],
                                 f'{b}_significantly_better': bool(eagp[j]), f'{a}_significantly_better': bool(fdgp[j]),
                                 f'folds_{b}_better': int((dj > 0).sum()), f'folds_{a}_better': int((dj < 0).sum()), 'folds_tied': int((dj == 0).sum())})

        if stem in SIDE_BY_SIDE:   # one panel: curves and band next to each other instead of stacked
            fig, row = plt.subplots(1, 2, sharex=True, figsize=(9.0, 2.75))
            axs = row.reshape(2, 1)
            axs[0, 0].set_xlabel(xlabel)
        else:
            fig, axs = plt.subplots(2, len(drawn), sharex=True, sharey='row', squeeze=False, figsize=(4.5 * len(drawn), 5.0))
        x_max = grid[0]
        for col, (panel, A, B, res, eagp, fdgp) in enumerate(drawn):
            tested = res['tested']
            x_max = max(x_max, grid[tested][-1])
            top, bottom = axs[0, col], axs[1, col]
            _median_iqr(top, grid, A, B, np.where(tested, 1.0, np.nan), top_loc)
            top.set_title(panel)
            _shade(bottom, _edges(grid, far_axis), eagp, fdgp)
            bottom.axhline(0, color='k', linewidth=0.8)
            bottom.fill_between(grid, res['lower'], res['upper'], where=tested, color='gray', alpha=0.35, lw=0)
            bottom.plot(grid[tested], res['mean'][tested], color='k', linewidth=1.2)
            bottom.set_xlabel(xlabel)
            bottom.grid()
            _band_legend(bottom, bottom_loc, 'mean difference')
        if stem in LEGEND_ROOM:
            axs[1, 0].set_ylim(bottom=LEGEND_ROOM[stem])
        axs[0, 0].set_ylabel(ylabel)
        axs[1, 0].set_ylabel(dlabel)
        for ax in axs.ravel():
            if far_axis:
                ax.set_xscale('symlog', linthresh=1e-3, linscale=0.5)
                ax.set_xlim(-2e-4, 12)
            else:
                ax.set_xlim(grid[0], x_max + 2)
        reports.append(_write(output_dir, stem, fig, lines, rows))
    return '\n\n'.join(reports)


def run(pipeline: Pipeline, folds: Sequence[FoldId], output_dir: Path, header: List[str]) -> str:
    """All tier-3 slice analyses, and a summary of the inference per panel (tier3_summary.{txt,xlsx})."""
    config, alpha, _, rho = _context(pipeline)
    summary: list = []
    reports = [far_vs_aa_time(pipeline, folds, output_dir, header, summary), far_vs_aa_time_by_se(pipeline, folds, output_dir, header),
               far_ratio_se_comparison(pipeline, folds, output_dir, header),
               auc_vs_aa_time(pipeline, folds, output_dir, header, summary), other_slices(pipeline, folds, output_dir, header, summary)]
    n_test = len(pipeline.participants) // config.cv.k
    lines = ['# Tier 3: summary of the inference per panel'] + header[1:] + [
        f'Every panel: paired difference per fold (above 0 = EAGP better) on a grid, two-sided simultaneous {1 - alpha:.0%} confidence '
        f'band, single-step max-|t| over the tested grid points. t = mean / SE, with the corrected repeated k-fold variance '
        f'SE² = (1/n + n_test/n_train)·s², n = folds at that grid point, n_test/n_train = {n_test}/{len(pipeline.participants) - n_test}.',
        f'Critical value c: the {1 - alpha:.0%} quantile of the maximum |t| under H0, simulated with {band.BAND_DRAWS} draws (observed fold '
        f'availability, pairwise correlation between grid points, shared between-fold component with relative variance {rho:.3g}).',
        f'Adjusted p of a grid point: share of null draws whose maximum |t| is at least its |t| (resolution {1 / band.BAND_DRAWS:g}). '
        f'Global p of a panel: the adjusted p of its largest |t|, i.e. the test of "no difference anywhere on the grid".',
        '"CIs within [L, U]": the lowest lower and the highest upper simultaneous 95% CI limit over the stated range.', '']
    for r in summary:
        lines.append(f'## {r["analysis"]}: {r["panel"]}')
        if r.get('note'):
            lines += [f'  {r["note"]}', '']
            continue
        lines += [f'  statistic {r["statistic"]}; {r["points_tested"]} of {r["grid_points"]} grid points tested '
                  f'({r["all tested points: at"]}), {r["folds_per_point"]} folds per point'] + r['report'] + ['']
    for r in summary:
        r.pop('report', None)
    report = '\n'.join(lines)
    (output_dir / 'tier3_summary.txt').write_text(report, encoding='utf-8')
    pd.DataFrame(summary).to_excel(output_dir / 'tier3_summary.xlsx', index=False)
    return '\n\n'.join(reports + [report])
