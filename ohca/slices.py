"""Tier 3: where in the objective space EAGP and FDGP differ, slice by slice.

Each analysis chooses, per fold and grid point, the operating point on the VALIDATION Pareto
front that meets the constraints with the best value of the objective of interest, and reports
that solution's TEST objectives (the test front is the validation set re-evaluated on test data,
in the same order). The chosen solution is kept even if it violates a constraint on test data;
selection never looks at test data. The policies are compared with a two-sided simultaneous 95%
band over the grid (band.py; corrected repeated k-fold variance, one family per panel). Above
0 / orange shading: EAGP significantly better; blue shading: FDGP significantly better.

  EMSA-FAR vs AA-time   lowest EMSA-FAR at a given AA-time, at EMSA-Se >= 60/80/95%.
                        Statistic log10(FAR_FDGP + o) - log10(FAR_EAGP + o) [alarms/day], o =
                        objectives.far_floor_per_day (0.001/day),
                        shown as the FAR ratio EAGP / FDGP.
  EMSA-Se vs EMSA-FAR   highest EMSA-Se at a given EMSA-FAR, at AA-time <= 20 s, <= 30 s and <=
                        the clinical limit (90 s, the end of the detection window).
                        Difference EAGP - FDGP [percentage points].
  AA-time vs EMSA-Se    shortest AA-time at a given EMSA-Se, at EMSA-FAR <= 0.1/day, <= 1/day
                        and <= the clinical limit (10/day). Difference FDGP - EAGP [s].
  LA-Se vs LA-FAR       highest LA-Se at a given LA-FAR, other objectives free.
                        Difference EAGP - FDGP [percentage points].

Where no validation solution of a fold meets the limits (or the chosen solution has no EMS
detection on test data, so no test EMS-alert time), the point is missing for that fold (never
imputed). A point is tested where both policies reach it in >= min_feasible_fraction
of the folds and in >= 3 folds together; a panel without testable points is reported as not
testable and not drawn. Outputs per analysis: <stem>.{png,pdf,txt,xlsx}.
"""
from __future__ import annotations

import hashlib
import pickle
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import List, Optional, Sequence

import matplotlib.lines
import matplotlib.patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import band, cache, plots, rng
from .cv import FoldId
from .pipeline import POLICIES, Pipeline

# Minimum EMSA sensitivity per panel of the EMSA-FAR vs AA-time slice
SCENARIOS = {'EMSA-Se ≥ 60%': 0.60, 'EMSA-Se ≥ 80%': 0.80, 'EMSA-Se ≥ 95%': 0.95}
FAR_GRID = np.concatenate([[0.0], np.logspace(-3, 1, 81)])   # alarms/day; 20 points per decade
SE_GRID = np.arange(50.0, 100.5, 1.0)                        # %
FDGP_BETTER_COLOR, EAGP_BETTER_COLOR = plots.COLORS   # shading in the policy's own line colour (blue FDGP, orange EAGP)
LEGEND_FONTSIZE = 6.5
# Lower y-limit of the difference row, so that the legends do not cover the band
LEGEND_ROOM = {'tier3_aa_time_vs_emsa_se': -4.0, 'tier3_la_se_vs_la_far': -3.5}
SIDE_BY_SIDE = set()   # single-panel figures laid out in one row (none: single-panel figures are stacked, one column wide)


def _offset(pipeline: Pipeline) -> float:
    """Offset of the log-FAR statistic [alarms/day] (objectives.far_floor_per_day), so that a FAR of 0 stays finite."""
    return pipeline.config.objectives.far_floor_per_day


def paired_fronts(pipeline: Pipeline, fold: FoldId, policy: str):
    """(validation front, test front) of one fold, index-paired: row i of both is the same solution."""
    val, test = pipeline.pareto(fold, 'val', policy), pipeline.pareto(fold, 'test', policy)
    if val.pareto_set != test.pareto_set:
        raise RuntimeError(f'{fold.name} {policy}: the test front is not the validation set in the same order')
    return val.pareto_front, test.pareto_front


def _running_best(key: np.ndarray, value: np.ndarray, maximize: bool) -> np.ndarray:
    """Sort by key (ascending, stable); per position the index (into the original arrays) of the best
    value so far. Ties keep the earlier solution (strict improvement)."""
    order = np.argsort(key, kind='stable')
    best = np.empty(len(order), dtype=np.int64)
    cur, cur_i = None, -1
    for pos, i in enumerate(order):
        v = value[i]
        if cur is None or (v > cur if maximize else v < cur):
            cur, cur_i = v, i
        best[pos] = cur_i
    return order, best


def _choose(key: np.ndarray, value: np.ndarray, grid: np.ndarray, maximize: bool) -> np.ndarray:
    """Per grid point g: index of the solution with the best value among those with key <= g (-1: none)."""
    out = np.full(len(grid), -1, dtype=np.int64)
    if len(key) == 0:
        return out
    order, best = _running_best(key, value, maximize)
    pos = np.searchsorted(key[order], grid, side='right') - 1
    out[pos >= 0] = best[pos[pos >= 0]]
    return out


def _map(idx: np.ndarray, chosen: np.ndarray) -> np.ndarray:
    """Indices into a subset (idx) -> indices into the whole front; -1 stays -1."""
    out = np.full(len(chosen), -1, dtype=np.int64)
    ok = chosen >= 0
    out[ok] = idx[chosen[ok]]
    return out


def _report(test_values: np.ndarray, chosen: np.ndarray) -> np.ndarray:
    """Test value of the chosen solution per grid point (NaN where none was chosen)."""
    out = np.full(len(chosen), np.nan)
    ok = chosen >= 0
    out[ok] = test_values[chosen[ok]]
    return out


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


LEGEND_LOCS = ('upper left', 'upper right', 'lower left', 'lower right', 'center left', 'center right', 'upper center', 'lower center')


def _covered(ax, legend) -> int:
    """Number of points on the data lines under the legend (display space, about one point per pixel).
    Data and reference lines count; bands and significance shading do not."""
    box = legend.get_window_extent().padded(2)
    inside = lambda xy: int(((xy[:, 0] >= box.x0) & (xy[:, 0] <= box.x1) & (xy[:, 1] >= box.y0) & (xy[:, 1] <= box.y1)).sum())
    n = 0
    for line in ax.lines:
        if not line.get_visible():
            continue
        xy = line.get_transform().transform(np.column_stack([line.get_xdata(), line.get_ydata()]).astype(float))
        n += inside(xy[np.isfinite(xy).all(1)])
        for p, q in zip(xy[:-1], xy[1:]):
            if np.isfinite(p).all() and np.isfinite(q).all():
                n += inside(p + np.linspace(0, 1, max(2, int(np.hypot(*(q - p)))))[:, None] * (q - p))
    return n


def _place_legends(fig) -> None:
    """Keep each legend's preferred location unless it covers a data line; then use the first location that covers
    none (or the fewest points). Covering confidence bands or shading is allowed."""
    fig.canvas.draw()
    for ax in fig.axes:
        legend = ax.get_legend()
        if legend is None or _covered(ax, legend) == 0:
            continue
        best = None
        for loc in LEGEND_LOCS:
            legend.set_loc(loc)
            fig.canvas.draw()
            n = _covered(ax, legend)
            if best is None or n < best[0]:
                best = (n, loc)
            if n == 0:
                break
        legend.set_loc(best[1])
        if best[0]:
            print(f'legend still covers {best[0]} line points: {ax.get_title()}')


def _write(output_dir: Path, stem: str, fig, lines: List[str], rows: List[dict]) -> str:
    fig.tight_layout()
    _place_legends(fig)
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
    if not tested.any():
        row = {'analysis': analysis, 'panel': panel, 'statistic': statistic, 'note': 'not testable (too few folds)'}
        lines = ['  not testable (too few folds)']
        row['report'] = lines
        return lines, row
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

def attainment_curve(val, test, threshold: float, times) -> np.ndarray:
    """Per t in times: the validation solution with the lowest EMSA-FAR among those with EMSA-Se >=
    threshold and AA-time <= t (validation values); returns its test EMSA-FAR [alarms/day] (NaN where
    no validation solution qualifies)."""
    times = np.asarray(times, dtype=float)
    se, far, aa = _objectives(val)
    idx = np.flatnonzero(se >= threshold * 100.0)
    chosen = _choose(aa[idx], far[idx], times, maximize=False)
    chosen = _map(idx, chosen)
    return _report(_objectives(test)[1], chosen)


# ---- disk memo of the expensive computations (attainment curves, simultaneous bands), so that a figure-only change
# reruns in minutes. Valid while the optimize-stage hash (fronts) is unchanged; the key holds every input.
MEMO_VERSION = 1
_memo_dir: Optional[Path] = None
_memo_hash = ''


def set_memo(config, variant: Optional[str] = None) -> None:
    """Memoise in <output_dir>/analysis_cache (main analysis) or a subfolder per robustness variant."""
    global _memo_dir, _memo_hash
    _memo_dir = config.paths.resolve('output_dir') / 'analysis_cache' / (variant or '')
    _memo_hash = f'{config.stage_hash("optimize")}-memo{MEMO_VERSION}'


def _memo(name: str, key, compute):
    if _memo_dir is None:
        return compute()
    path = _memo_dir / f'{name}-{hashlib.sha1(pickle.dumps(key, protocol=4)).hexdigest()[:20]}.pkl'
    if cache.is_valid(path, _memo_hash):
        return cache.load_pickle(path, _memo_hash)
    value = compute()
    cache.save_pickle(path, value, _memo_hash)
    return value


def _band(d, avail, testable, rho, gen, level=0.95, **kw):
    """band.simultaneous_band, memoised (key: all inputs, including the generator state)."""
    key = (np.asarray(d), np.asarray(avail), np.asarray(testable), float(rho), gen.bit_generator.state, level, sorted(kw.items()))
    return _memo('band', key, lambda: band.simultaneous_band(d, avail, testable, rho, gen, level, **kw))


def curves(pipeline: Pipeline, folds: Sequence[FoldId], threshold: float, times: np.ndarray):
    """Per fold (rows) and time (columns) the attainment curves of FDGP and EAGP (memoised)."""
    key = ([f'{f.r}:{f.k}' for f in folds], float(threshold), np.asarray(times, dtype=float))
    return _memo('curves', key, lambda: _curves(pipeline, folds, threshold, times))


def _curves(pipeline: Pipeline, folds: Sequence[FoldId], threshold: float, times: np.ndarray):
    return tuple(np.array([attainment_curve(*paired_fronts(pipeline, f, p), threshold, times) for f in folds]) for p in POLICIES)


def log_difference(gA: np.ndarray, gB: np.ndarray, offset: float) -> np.ndarray:
    """log10(FAR_FDGP + offset) - log10(FAR_EAGP + offset): positive where EAGP is better; NaN
    where a policy is infeasible."""
    with np.errstate(all='ignore'):
        d = np.log10(gA + offset) - np.log10(gB + offset)
    return np.where(np.isfinite(gA) & np.isfinite(gB), d, np.nan)


def far_vs_aa_time(pipeline: Pipeline, folds: Sequence[FoldId], output_dir: Path, header: List[str], summary: Optional[list] = None) -> str:
    """Lowest EMSA-FAR at a given AA-time, one column per EMSA-Se level (tier3_emsa_far_vs_aa_time.*).

    Top row: attainment curves of both policies (median, IQR). Bottom row: the band for the FAR
    ratio EAGP / FDGP (geometric mean over folds, with the offset of the statistic);
    1 is parity, below 1 EAGP lower."""
    a, b = POLICIES
    config, alpha, min_frac, rho = _context(pipeline)
    LOG_OFFSET = _offset(pipeline)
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
    plotted = list(data)   # every EMSA-Se level gets a panel; a level that is not testable is marked as such

    fig, axs = plt.subplots(2, len(plotted), sharex=True, sharey='row', squeeze=False, figsize=(plots.FULL_WIDTH, 4.0))
    rows = []
    edges = np.append(band_grid - step / 2, band_grid[-1] + step / 2)
    for scenario, (threshold, gA, gB, both, testable) in data.items():
        lines.append(f'## {scenario}')
        if not testable.any():
            lines += ['  not testable (too few folds feasible for both policies); not drawn in the figure', '']
            if summary is not None:
                summary.append({'analysis': 'EMSA-FAR vs AA-time', 'panel': scenario, 'note': 'not testable (too few folds feasible for both policies)'})
            col = plotted.index(scenario)
            axs[0, col].set_title(scenario)
            for ax in axs[:, col]:
                ax.text(0.5, 0.5, 'Not attainable', transform=ax.transAxes, ha='center', va='center', color='0.35')
            continue
        col = plotted.index(scenario)
        top, bottom = axs[0, col], axs[1, col]
        gA_plot, gB_plot = curves(pipeline, folds, threshold, t_grid)
        feasA, feasB = np.isfinite(gA_plot), np.isfinite(gB_plot)
        shown = np.where((np.minimum(feasA.mean(0), feasB.mean(0)) >= min_frac) & ((feasA & feasB).sum(0) >= 2), 1.0, np.nan)
        _median_iqr(top, t_grid, gA_plot, gB_plot, shown, 'upper right')
        top.set_yscale('symlog', linthresh=LOG_OFFSET, linscale=0.5)
        top.set(title=scenario, ylim=(-2e-4, 12))

        res = _band(np.where(both, log_difference(gA, gB, LOG_OFFSET), 0.0), both, testable, rho,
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
        # The space above the band is free in every panel
        _band_legend(bottom, 'upper left', 'mean ratio')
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


# ---------------------------------------------------------------------------
# EMSA-Se vs EMSA-FAR, AA-time vs EMSA-Se, LA-Se vs LA-FAR
# ---------------------------------------------------------------------------

def _objectives(front):
    """EMSA-Se [%], EMSA-FAR [alarms/day], AA-time [s] of all solutions."""
    se = np.array([ov['EMSA_sensitivity'] for ov in front], dtype=float) * 100.0
    far = np.array([ov['EMSA_false_alarm_rate'] for ov in front], dtype=float) * 86400.0
    aa = np.array([ov['EMS_response_time'] for ov in front], dtype=float)
    return se, far, aa


def detection_at_far(val, test, grid: np.ndarray, aa_limit: Optional[float] = None) -> np.ndarray:
    """Per x in grid: the validation solution with the highest EMSA-Se among those with EMSA-FAR <=
    x [alarms/day] (and AA-time <= aa_limit [s]); returns its test EMSA-Se [%] (NaN: none qualifies)."""
    se, far, aa = _objectives(val)
    idx = np.flatnonzero(aa <= aa_limit) if aa_limit is not None else np.arange(len(se))
    chosen = _choose(far[idx], se[idx], np.asarray(grid, float), maximize=True)
    chosen = _map(idx, chosen)
    return _report(_objectives(test)[0], chosen)


def aa_time_at_se(val, test, grid: np.ndarray, far_limit: Optional[float] = None) -> np.ndarray:
    """Per x in grid: the validation solution with the shortest AA-time among those with EMSA-Se >=
    x [%] (and EMSA-FAR <= far_limit [alarms/day]); returns its test AA-time [s] (NaN: none qualifies,
    or no EMS detection on test data)."""
    se, far, aa = _objectives(val)
    idx = np.flatnonzero(far <= far_limit) if far_limit is not None else np.arange(len(se))
    chosen = _choose(-se[idx], aa[idx], -np.asarray(grid, float), maximize=False)
    chosen = _map(idx, chosen)
    return _report(_objectives(test)[2], chosen)


def la_detection_at_far(val, test, grid: np.ndarray, limit: Optional[float] = None) -> np.ndarray:
    """Per x in grid: the validation solution with the highest LA-Se among those with LA-FAR <= x
    [alarms/day]; returns its test LA-Se [%] (NaN where none qualifies)."""
    def renamed(front):
        return [{'EMSA_sensitivity': ov['LA_sensitivity'], 'EMSA_false_alarm_rate': ov['LA_false_alarm_rate'],
                 'EMS_response_time': 0.0} for ov in front]
    return detection_at_far(renamed(val), renamed(test), grid)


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
    limit = float(config.objectives.clinical_nadir['EMS_response_time'])
    return limit, f'AA-time ≤ {limit:g} s'


def other_slices(pipeline: Pipeline, folds: Sequence[FoldId], output_dir: Path, header: List[str], summary: Optional[list] = None,
                 only: Optional[str] = None) -> str:
    """EMSA-Se vs EMSA-FAR, AA-time vs EMSA-Se and LA-Se vs LA-FAR: figure, report and table each."""
    a, b = POLICIES
    config, alpha, min_frac, rho = _context(pipeline)
    loaded: dict = {}

    def fronts(p):   # loaded only when a curve is not in the memo
        if p not in loaded:
            loaded[p] = [paired_fronts(pipeline, f, p) for f in folds]
        return loaded[p]

    reports = []
    for stem, title, curve, grid, sign, xlabel, ylabel, dlabel, (top_loc, bottom_loc), panels in SLICES:
        if only is not None and stem != only:
            continue
        far_axis = grid is FAR_GRID
        unit, fmt = (' alarms/day', '.2g') if far_axis else ('%', 'g')
        diff = f'{b} − {a}' if sign > 0 else f'{a} − {b}'
        lines = [f'# Tier 3: {title}'] + header[1:] + [
            f'Per fold: the validation solution with the {"highest" if sign > 0 else "shortest"} {ylabel.split(" [")[0]} among those that meet the panel\'s limit '
            f'at each {xlabel.split(" [")[0]} (validation values); its test {ylabel.split(" [")[0]} is reported. Difference {diff}, above 0 = {b} better. '
            f'Missing where no solution qualifies (never imputed).',
            f'Two-sided simultaneous {1 - alpha:.0%} band (single-step max |t|, corrected repeated k-fold variance), one per panel. '
            f'Points are tested where both policies reach them in ≥ {min_frac:.0%} of the folds and in ≥ 3 folds together.', '']
        rows, drawn = [], []
        for key, panel, limit in panels:
            if panel is None:
                limit, panel = _clinical_limit(config, limit)
            A, B = _memo('slice', ([f'{f.r}:{f.k}' for f in folds], stem, np.asarray(grid), limit),
                         lambda: tuple(np.array([curve(val, test, grid, limit) for val, test in fronts(p)]) for p in POLICIES))
            both, testable = _testable(A, B, min_frac)
            with np.errstate(all='ignore'):
                d = np.where(both, sign * (B - A), np.nan)
            res = _band(np.nan_to_num(d), both, testable, rho, rng.generator(config.seed.base_seed, 'plane_band', key),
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
            fig, row = plt.subplots(1, 2, sharex=True, figsize=(plots.FULL_WIDTH, 2.4))
            axs = row.reshape(2, 1)
            axs[0, 0].set_xlabel(xlabel)
        else:
            fig, axs = plt.subplots(2, max(len(drawn), 1), sharex=True, sharey='row', squeeze=False,
                                    figsize=(plots.COLUMN_WIDTH if len(drawn) <= 1 else plots.FULL_WIDTH, 4.0))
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


def _task(args):
    """One tier-3 analysis in its own process: (report, summary rows)."""
    config, variant, fold_texts, output_dir, header, task = args
    set_memo(config, variant)
    pipeline = Pipeline(config, progress=False, variant=variant)
    folds = [FoldId.parse(f) for f in fold_texts]
    summary: list = []
    if task == 'far_vs_aa_time':
        report = far_vs_aa_time(pipeline, folds, output_dir, header, summary)
    else:
        report = other_slices(pipeline, folds, output_dir, header, summary, only=task.split(':', 1)[1])
    return report, summary


def run(pipeline: Pipeline, folds: Sequence[FoldId], output_dir: Path, header: List[str]) -> str:
    """All tier-3 slice analyses, and a summary of the inference per panel (tier3_summary.{txt,xlsx})."""
    config, alpha, _, rho = _context(pipeline)
    # The analyses are independent: one process each (results identical to running them in turn; the summary keeps
    # the fixed order of the tasks).
    tasks = ['far_vs_aa_time'] + [f'other:{s[0]}' for s in SLICES]
    args = [(config, pipeline.variant, [f'{f.r}:{f.k}' for f in folds], output_dir, header, t) for t in tasks]
    with ProcessPoolExecutor(max_workers=len(tasks)) as pool:
        results = list(pool.map(_task, args))
    reports = [r for r, _ in results]
    summary: list = [row for _, rows in results for row in rows]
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
