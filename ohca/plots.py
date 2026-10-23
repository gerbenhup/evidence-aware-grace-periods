"""Figures: Pareto-front slices, 2-D empirical attainment differences, violins, mechanism analysis."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib.colors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting

# Display conventions shared by all figures: name, unit transform, axis limits, scale.
# False-alarm rates are shown on log axes; rates below FAR_FLOOR, including
# exactly zero, are drawn at the floor.
FAR_FLOOR = 1e-3


def _far(x):
    return np.maximum(np.asarray(x, dtype=float) * 86400, FAR_FLOOR)


DISPLAY = {
    'LA_sensitivity':        ('LA-Se [%]',             lambda x: np.asarray(x) * 100, (-5, 105),         'linear'),
    'LA_false_alarm_rate':   ('LA-FAR [alarms/day]',   _far,                           (FAR_FLOOR / 1.5, 15), 'log'),
    'EMSA_sensitivity':      ('EMSA-Se [%]',           lambda x: np.asarray(x) * 100, (-5, 105),         'linear'),
    'EMSA_false_alarm_rate': ('EMSA-FAR [alarms/day]', _far,                           (FAR_FLOOR / 1.5, 15), 'log'),
    'EMS_response_time':     ('AA-time [s]',           lambda x: np.asarray(x),        (-5, 65),          'linear'),
}
SELECTED_SLICES = [
    ('LA_sensitivity', 'LA_false_alarm_rate'),
    ('EMS_response_time', 'EMSA_sensitivity'),
    ('EMSA_sensitivity', 'EMSA_false_alarm_rate'),
    ('EMS_response_time', 'EMSA_false_alarm_rate'),
]
COLORS = ('tab:blue', 'tab:orange')


def save_figure(fig, stem: Path, dpi: int = 300) -> None:
    """Write the figure as PNG and PDF next to each other (`stem` without suffix). A file that
    cannot be written (e.g. open in a viewer on Windows) is reported, not fatal."""
    for suffix in ('.png', '.pdf'):
        try:
            fig.savefig(stem.with_suffix(suffix), dpi=dpi, bbox_inches='tight')
        except PermissionError as e:
            print(f'WARNING: {stem.with_suffix(suffix)} not written ({e.strerror}); close it in the viewer and rerun')


SLICE_LIMS = {'LA-Se [%]': (-5, 105), 'EMSA-Se [%]': (-5, 105), 'AA-time [s]': (-5, 95)}
_MINIMIZE = {'LA-Se [%]': False, 'EMSA-Se [%]': False, 'LA-FAR [alarms/day]': True, 'EMSA-FAR [alarms/day]': True, 'AA-time [s]': True}


def _display_units(front: Sequence[Dict[str, float]]) -> pd.DataFrame:
    df = pd.DataFrame(list(front))
    if len(df):
        df['LA-Se [%]'] = df.LA_sensitivity * 100
        df['EMSA-Se [%]'] = df.EMSA_sensitivity * 100
        df['LA-FAR [alarms/day]'] = df.LA_false_alarm_rate * 86400
        df['EMSA-FAR [alarms/day]'] = df.EMSA_false_alarm_rate * 86400
        df['AA-time [s]'] = df.EMS_response_time
    return df


def _front_2d(ax, df: pd.DataFrame, x: str, y: str, color: str, label: str) -> None:
    """Faint dots for all points; solid staircase for the 2-D non-dominated subset.
    The staircase follows the x objective: for a minimised x a value holds from its x
    onward ('post'), for a maximised x it holds up to its x ('pre')."""
    ax.scatter(df[x], df[y], s=4, color=color, alpha=0.12, lw=0, rasterized=True)
    if len(df) == 0:
        return
    pts = np.column_stack([df[x] * (1 if _MINIMIZE[x] else -1), df[y] * (1 if _MINIMIZE[y] else -1)])
    nd = df.iloc[NonDominatedSorting().do(pts, only_non_dominated_front=True)].sort_values(x)
    ax.step(nd[x], nd[y], where='post' if _MINIMIZE[x] else 'pre', color=color, lw=1.5)
    ax.plot(nd[x], nd[y], '.', color=color, ms=6, label=label)


def _axes(ax, x: str, y: str) -> None:
    ax.set_xlabel(x)
    ax.set_ylabel(y)
    for label, set_scale, set_lim in ((x, ax.set_xscale, ax.set_xlim), (y, ax.set_yscale, ax.set_ylim)):
        if 'FAR' in label:
            set_scale('symlog', linthresh=1e-3, linscale=0.5)
            set_lim(-2e-4, 25)
        else:
            set_lim(SLICE_LIMS[label])
    ax.grid()


def pareto_slices(fronts: Dict[str, Sequence[Dict[str, float]]], output: Optional[Path] = None,
                  slices: Sequence[Tuple[str, str]] = SELECTED_SLICES, n_rows: int = 2):
    """The four key slices of the test Pareto fronts (2x2 layout). Lines: the best achievable
    trade-off between the two plotted objectives (2-D projection; the other objectives are not
    constrained). Dots: all Pareto solutions. FAR axes are symlog so that zero false alarms
    are plotted at 0."""
    frames = {name: _display_units(front) for name, front in fronts.items()}
    n_cols = int(np.ceil(len(slices) / n_rows))
    fig, axs = plt.subplots(n_rows, n_cols, squeeze=False)
    for i, (x, y) in enumerate(slices):
        ax = axs[i // n_cols, i % n_cols]
        lx, ly = DISPLAY[x][0], DISPLAY[y][0]
        for (name, df), color in zip(frames.items(), COLORS):
            _front_2d(ax, df, lx, ly, color, name)
        _axes(ax, lx, ly)
        ax.legend()
    plt.tight_layout()
    if output is not None:
        save_figure(fig, output)
        with pd.ExcelWriter(output.with_suffix('.xlsx')) as writer:
            for name, df in frames.items():
                df.to_excel(writer, sheet_name=name[:31], index=False)
    plt.close(fig)


def metric_violins(values: Dict[str, np.ndarray], labels: Dict[str, Tuple[str, str]], output: Optional[Path] = None,
                   directions: Optional[Dict[str, str]] = None, title: Optional[str] = None) -> None:
    """One panel per metric: per-fold values of the two policies (or of the two directions
    of a binary indicator), with medians and quartiles. With five metrics (tier 1 + tier 2):
    the first on the left, centred between two rows, the other four in a 2 x 2 grid."""
    if len(values) == 5:
        fig = plt.figure(figsize=(9.6, 5))
        grid = fig.add_gridspec(4, 3)
        axs = [fig.add_subplot(grid[1:3, 0])] + [fig.add_subplot(grid[r:r + 2, c]) for r in (0, 2) for c in (1, 2)]
    else:
        axs = plt.subplots(1, len(values), squeeze=False, figsize=(3.2 * len(values), 4))[1][0]
        fig = axs[0].figure
    for ax, (metric, v) in zip(axs, values.items()):
        for i in range(2):
            col = v[:, i][np.isfinite(v[:, i])]
            if len(col) > 1:
                parts = ax.violinplot([col], positions=[i + 1], showmedians=True, quantiles=[[0.25, 0.75]])
                for body in parts['bodies']:
                    body.set_facecolor(COLORS[i])
                    body.set_alpha(0.4)
                for key in ('cmedians', 'cmins', 'cmaxes', 'cbars', 'cquantiles'):
                    if key in parts:
                        parts[key].set_color(COLORS[i])
            ax.scatter(np.full(len(col), i + 1.0), col, s=10, color=COLORS[i], zorder=3)
        ax.set_xticks([1, 2])
        ax.set_xticklabels(labels.get(metric, ('FDGP', 'EAGP')))
        ax.yaxis.grid(True)
        subtitle = f'\n({directions[metric]})' if directions and metric in directions else ''
        ax.set_title(metric + subtitle, fontsize=10)
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    if output is not None:
        save_figure(fig, output, dpi=200)
    plt.close(fig)


def eaf_difference_2d(fronts_a: List[Sequence[dict]], fronts_b: List[Sequence[dict]], names: Tuple[str, str],
                      minimization: Dict[str, bool], output: Optional[Path] = None,
                      slices: Sequence[Tuple[str, str]] = SELECTED_SLICES, n_rows: int = 2):
    """Exact first-order EAF difference EAF_A - EAF_B of the 2-D projections of the fold fronts
    (descriptive; attainment of the grid cell's lower-left corner in minimisation form)."""
    half = 128
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list(
        'eaf_diverging', np.vstack([plt.get_cmap('Oranges')(np.linspace(1.0, 0.0, half)), plt.get_cmap('Blues')(np.linspace(0.0, 1.0, half))]))
    nds = NonDominatedSorting()
    results = []
    for x, y in slices:
        (lx, fx, xlim, xs), (ly, fy, ylim, ys) = DISPLAY[x], DISPLAY[y]
        sx = 1.0 if minimization[x] else -1.0
        sy = 1.0 if minimization[y] else -1.0
        lo_x, hi_x = (xlim[0], xlim[1]) if sx > 0 else (-xlim[1], -xlim[0])
        lo_y, hi_y = (ylim[0], ylim[1]) if sy > 0 else (-ylim[1], -ylim[0])

        def project(front):
            if len(front) == 0:
                return np.empty((0, 2))
            pts = np.column_stack([fx([ov[x] for ov in front]) * sx, fy([ov[y] for ov in front]) * sy]).astype(float)
            pts = pts[(pts[:, 0] <= hi_x) & (pts[:, 1] <= hi_y)]
            if len(pts) == 0:
                return pts
            pts = pts[nds.do(pts, only_non_dominated_front=True)]
            pts = pts[np.argsort(pts[:, 0])]
            _, first = np.unique(pts[:, 0], return_index=True)
            return pts[np.sort(first)]

        pa = [project(f) for f in fronts_a]
        pb = [project(f) for f in fronts_b]
        coords = [p for p in pa + pb if len(p)]
        all_x = np.concatenate([[lo_x, hi_x]] + [p[:, 0] for p in coords])
        all_y = np.concatenate([[lo_y, hi_y]] + [p[:, 1] for p in coords])
        x_edges = np.unique(all_x[(all_x >= lo_x) & (all_x <= hi_x)])
        y_edges = np.unique(all_y[(all_y >= lo_y) & (all_y <= hi_y)])

        def eaf(fold_points):
            counts = np.zeros((len(x_edges) - 1, len(y_edges) - 1))
            for pts in fold_points:
                if len(pts) == 0:
                    continue
                idx = np.searchsorted(pts[:, 0], x_edges, side='right') - 1
                frontier = np.full(len(x_edges), np.inf)
                frontier[idx >= 0] = pts[idx[idx >= 0], 1]
                counts += frontier[:-1, None] <= y_edges[None, :-1]
            return counts / max(len(fold_points), 1)

        delta = eaf(pa) - eaf(pb)
        x_disp, y_disp = x_edges * sx, y_edges * sy
        if x_disp[0] > x_disp[-1]:
            x_disp, delta = x_disp[::-1], delta[::-1, :]
        if y_disp[0] > y_disp[-1]:
            y_disp, delta = y_disp[::-1], delta[:, ::-1]
        results.append((delta, x_disp, y_disp, (lx, xlim, xs), (ly, ylim, ys)))

    vmax = max((np.max(np.abs(r[0])) for r in results if r[0].size), default=0.0) or 1.0 / max(len(fronts_a), 1)
    n_cols = int(np.ceil(len(slices) / n_rows))
    fig, axs = plt.subplots(n_rows, n_cols, squeeze=False, figsize=(5 * n_cols, 4 * n_rows))
    pcm = None
    for i, (delta, x_disp, y_disp, (lx, xlim, xs), (ly, ylim, ys)) in enumerate(results):
        ax = axs[i // n_cols, i % n_cols]
        pcm = ax.pcolormesh(x_disp, y_disp, delta.T, cmap=cmap, vmin=-vmax, vmax=vmax, shading='flat', rasterized=True)
        ax.set(xlabel=lx, ylabel=ly, xlim=xlim, ylim=ylim, xscale=xs, yscale=ys)
        ax.grid()
    fig.subplots_adjust(right=0.88)
    fig.colorbar(pcm, cax=fig.add_axes([0.91, 0.12, 0.02, 0.76]), label=f'ΔEAF ({names[0]} − {names[1]})')
    if output is not None:
        save_figure(fig, output)
        arrays = {}
        for delta, x_disp, y_disp, (lx, *_), (ly, *_) in results:
            key = ''.join(ch if ch.isalnum() else '_' for ch in f'{lx}_vs_{ly}')
            arrays.update({f'{key}__delta': delta, f'{key}__x_edges': x_disp, f'{key}__y_edges': y_disp})
        np.savez_compressed(output.with_suffix('.npz'), **arrays)
    plt.close(fig)




def escalation_curves(t: np.ndarray, curves: Sequence[tuple], output: Optional[Path] = None) -> None:
    """Mechanism analysis: % of local alarms escalated to an EMS alarm by time since the local alarm
    (wearer silent). `curves`: (label, color, linestyle, mean, CI low, CI high) per line."""
    fig, ax = plt.subplots(figsize=(5.5, 3))
    for label, color, ls, mean, lo, hi in curves:
        ax.fill_between(t, np.clip(lo, 0, 100), np.clip(hi, 0, 100), color=color, alpha=0.18, lw=0)
        ax.plot(t, mean, color=color, ls=ls, lw=1.8, label=label)
    ax.set_xlabel('Time since local alarm [s]')
    ax.set_ylabel('Local alarms\nescalated to EMS [%]')
    ax.set_xlim(t[0], t[-1]); ax.set_ylim(0, 100); ax.grid(alpha=0.3)
    ax.legend(loc='lower right', labelspacing=0.25, borderaxespad=0.3, handlelength=1.8)
    fig.tight_layout()
    if output is not None:
        save_figure(fig, output, dpi=200)
    plt.close(fig)


def cancel_thresholds(values: Dict[str, np.ndarray], lower_bound: float, floor: float, output: Optional[Path] = None) -> None:
    """Mechanism analysis (supplementary): EAGP's tuned cancellation thresholds, log10(tau / O*), against
    the lower bound of the search range and the lowest odds the posterior can reach."""
    fig, axes = plt.subplots(1, len(values), figsize=(4.5 * len(values), 3.2), sharey=True, squeeze=False)
    for ax, (label, v) in zip(axes[0], values.items()):
        ax.hist(np.clip(v, lower_bound, None), bins=np.arange(lower_bound - 0.5, 10.6, 0.5), color=COLORS[1], alpha=0.7)
        ax.axvline(lower_bound, color='k', ls='--', lw=1, label='lower bound of the search range')
        ax.axvline(floor, color='tab:red', ls=':', lw=1.5, label='lowest reachable odds')
        ax.set_xlabel(f'log$_{{10}}$({label} / O*)')
        ax.grid(alpha=0.3)
    axes[0, 0].set_ylabel('EAGP solutions')
    axes[0, 0].legend(loc='upper right')
    fig.tight_layout()
    if output is not None:
        save_figure(fig, output, dpi=200)
    plt.close(fig)
