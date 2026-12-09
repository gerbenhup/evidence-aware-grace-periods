"""Figure conventions (print sizes, colours, display units) and the EAF-difference figure (manuscript Figure 9)."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib.colors
import matplotlib.pyplot as plt
import numpy as np
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting

# Display conventions shared by all figures: name, unit transform, axis limits, scale.
# False-alarm rates are shown on symlog axes (linear below FAR_LINTHRESH), so that zero false alarms is drawn at 0,
# as in the tier-3 figures.
FAR_LINTHRESH = 1e-3


def _far(x):
    return np.asarray(x, dtype=float) * 86400


DISPLAY = {
    'LA_sensitivity':        ('LA-Se [%]',             lambda x: np.asarray(x) * 100, (-5, 105),         'linear'),
    'LA_false_alarm_rate':   ('LA-FAR [alarms/day]',   _far,                           (0, 15),          'symlog'),
    'EMSA_sensitivity':      ('EMSA-Se [%]',           lambda x: np.asarray(x) * 100, (-5, 105),         'linear'),
    'EMSA_false_alarm_rate': ('EMSA-FAR [alarms/day]', _far,                           (0, 15),          'symlog'),
    'EMS_response_time':     ('AA-time [s]',           lambda x: np.asarray(x),        (-5, 65),          'linear'),
}
SELECTED_SLICES = [
    ('LA_sensitivity', 'LA_false_alarm_rate'),
    ('EMS_response_time', 'EMSA_sensitivity'),
    ('EMSA_sensitivity', 'EMSA_false_alarm_rate'),
    ('EMS_response_time', 'EMSA_false_alarm_rate'),
]
COLORS = ('tab:blue', 'tab:orange')

# Print layout (Elsevier cas-dc, two columns): figures are drawn at their printed width, so LaTeX does not scale them.
FULL_WIDTH = 494 / 72      # in (174 mm, both columns)
COLUMN_WIDTH = 238 / 72    # in (84 mm, one column)
plt.rcParams.update({
    'font.size': 8, 'axes.titlesize': 8, 'axes.labelsize': 8, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
    'legend.fontsize': 6.5, 'legend.title_fontsize': 7, 'figure.titlesize': 8,
    'lines.linewidth': 1.2, 'axes.linewidth': 0.6, 'grid.linewidth': 0.4, 'patch.linewidth': 0.6,
    'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'xtick.major.size': 2.5, 'ytick.major.size': 2.5,
    'xtick.minor.width': 0.4, 'ytick.minor.width': 0.4, 'xtick.minor.size': 1.5, 'ytick.minor.size': 1.5,
    'legend.handlelength': 1.6, 'legend.borderpad': 0.3, 'legend.labelspacing': 0.25, 'legend.borderaxespad': 0.3,
    'pdf.fonttype': 42, 'ps.fonttype': 42,   # embed TrueType fonts (Elsevier: embedded fonts, vector PDF)
})


def save_figure(fig, stem: Path, dpi: int = 300) -> None:
    """Write the figure as PNG and PDF next to each other (`stem` without suffix). A file that
    cannot be written (e.g. open in a viewer on Windows) is reported, not fatal."""
    for suffix in ('.png', '.pdf'):
        try:
            fig.savefig(stem.with_suffix(suffix), dpi=dpi)   # no tight bbox: keep the printed size exactly
        except PermissionError as e:
            print(f'WARNING: {stem.with_suffix(suffix)} not written ({e.strerror}); close it in the viewer and rerun')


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
    fig, axs = plt.subplots(n_rows, n_cols, squeeze=False, figsize=(FULL_WIDTH, FULL_WIDTH * 0.7 * n_rows / n_cols),
                            layout='constrained')
    pcm = None
    for i, (delta, x_disp, y_disp, (lx, xlim, xs), (ly, ylim, ys)) in enumerate(results):
        ax = axs[i // n_cols, i % n_cols]
        pcm = ax.pcolormesh(x_disp, y_disp, delta.T, cmap=cmap, vmin=-vmax, vmax=vmax, shading='flat', rasterized=True)
        ax.set(xlabel=lx, ylabel=ly)
        for scale, set_scale, lim, set_lim in ((xs, ax.set_xscale, xlim, ax.set_xlim), (ys, ax.set_yscale, ylim, ax.set_ylim)):
            set_scale(scale, **({'linthresh': FAR_LINTHRESH, 'linscale': 0.5} if scale == 'symlog' else {}))
            set_lim(-2e-4 if scale == 'symlog' else lim[0], lim[1])   # a little room below 0, as in the tier-3 figures
        ax.grid()
    cbar = fig.colorbar(pcm, ax=axs, shrink=0.9, aspect=30, label=f'ΔEAF ({names[0]} − {names[1]})')   # constrained layout: no overlap
    for name, (start, end) in ((names[0], (0.55, 0.95)), (names[1], (0.45, 0.05))):
        cbar.ax.annotate('', xy=(5.2, end), xytext=(5.2, start), xycoords='axes fraction',
                         arrowprops=dict(arrowstyle='->', color='0.25', lw=0.8))
        cbar.ax.text(6.0, (start + end) / 2, f'{name} better', transform=cbar.ax.transAxes, rotation=90, ha='left', va='center')
    if output is not None:
        save_figure(fig, output)
        arrays = {}
        for delta, x_disp, y_disp, (lx, *_), (ly, *_) in results:
            key = ''.join(ch if ch.isalnum() else '_' for ch in f'{lx}_vs_{ly}')
            arrays.update({f'{key}__delta': delta, f'{key}__x_edges': x_disp, f'{key}__y_edges': y_disp})
        np.savez_compressed(output.with_suffix('.npz'), **arrays)
    plt.close(fig)
