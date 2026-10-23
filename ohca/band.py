"""Simultaneous confidence bands over a grid.

Used by slices.py. For a paired difference per fold (rows) and grid point (columns), the band
is the single-step max-t band for the column means, with the variance correction of the
corrected repeated k-fold t-test (1/n + n_test/n_train). The null distribution of the
maximum (absolute) t is simulated with the observed availability pattern, the pairwise
correlation between grid points and the between-fold dependence that the corrected test
assumes. The band is two-sided: a policy is significantly better (family-wise error alpha over
the grid) wherever the band excludes 0 on its side.
"""
from __future__ import annotations

from typing import Dict

import numpy as np

BAND_DRAWS = 100_000


def masked_mean_se(d: np.ndarray, avail: np.ndarray, rho: float):
    """Column mean and corrected SE over the available rows (axis -2). The correction is that
    of the corrected repeated k-fold test: var * (1/n + rho), rho = n_test/n_train."""
    n = avail.sum(0)
    with np.errstate(all='ignore'):
        mean = np.where(avail, d, 0.0).sum(-2) / n
        var = (np.where(avail, d - mean[..., None, :], 0.0) ** 2).sum(-2) / (n - 1)
        se = np.sqrt((1 / n + rho) * var)
    return mean, se, var, n


def pairwise_correlation(d: np.ndarray, avail: np.ndarray) -> np.ndarray:
    """Correlation between columns over the rows available in both, made positive
    semi-definite by eigenvalue clipping."""
    J = d.shape[1]
    R = np.eye(J)
    for a in range(J):
        for b in range(a + 1, J):
            m = avail[:, a] & avail[:, b]
            if m.sum() >= 3 and d[m, a].std() > 0 and d[m, b].std() > 0:
                R[a, b] = R[b, a] = np.corrcoef(d[m, a], d[m, b])[0, 1]
    vals, vecs = np.linalg.eigh(R)
    R = (vecs * np.clip(vals, 0, None)) @ vecs.T
    s = np.sqrt(np.diag(R))
    return R / np.outer(s, s)


def max_t_null(d: np.ndarray, avail: np.ndarray, rho: float, gen: np.random.Generator, draws: int = BAND_DRAWS) -> np.ndarray:
    """Null draws (draws x columns) of the corrected t-statistics, simulated with the
    observed availability pattern. Folds share a common component (variance rho relative to
    the fold-specific one), the dependence that the corrected test assumes; both components
    have the pairwise correlation of the columns of d."""
    n, J = d.shape
    R = pairwise_correlation(d, avail)
    vals, vecs = np.linalg.eigh(R)
    root = (vecs * np.sqrt(np.clip(vals, 0, None))).T
    out = np.empty((draws, J))
    chunk = 1000
    for start in range(0, draws, chunk):
        m = min(chunk, draws - start)
        e = gen.standard_normal((m, n, J)) @ root
        u = np.sqrt(rho) * gen.standard_normal((m, 1, J)) @ root
        mean, se, _, _ = masked_mean_se(u + e, avail, rho)
        out[start:start + m] = mean / se
    return out


def simultaneous_band(d: np.ndarray, avail: np.ndarray, testable: np.ndarray, rho: float, gen: np.random.Generator,
                      level: float = 0.95, draws: int = BAND_DRAWS) -> Dict[str, np.ndarray]:
    """Simultaneous band (single-step max-t) for the column means of d (folds x grid points),
    each column over its own available folds; two-sided (max |t|). Columns that are not
    testable or have zero variance get no t-statistic and are left out of the max-statistic;
    a tested column without variance has its mean as bounds."""
    mean, se, var, n = masked_mean_se(d, avail, rho)
    tested = testable & (n >= 3)
    degenerate = tested & ~(np.nan_to_num(var) > 1e-15)
    ok = tested & ~degenerate
    J = d.shape[1]
    T = np.full(J, np.nan)
    lower = np.full(J, np.nan)
    upper = np.full(J, np.nan)
    p_adj = np.full(J, np.nan)
    c = np.nan
    if ok.any():
        T[ok] = mean[ok] / se[ok]
        null = max_t_null(np.where(avail, d, 0.0)[:, ok], avail[:, ok], rho, gen, draws)
        mx = np.abs(null).max(axis=1)
        c = float(np.quantile(mx, level))
        lower[ok] = mean[ok] - c * se[ok]
        upper[ok] = mean[ok] + c * se[ok]
        p_adj[ok] = [np.mean(mx >= abs(t)) for t in T[ok]]
    lower[degenerate] = upper[degenerate] = mean[degenerate]
    T[degenerate] = np.where(mean[degenerate] > 0, np.inf, np.where(mean[degenerate] < 0, -np.inf, 0.0))
    p_adj[degenerate] = np.where(mean[degenerate] != 0, 0.0, 1.0)
    return {'mean': mean, 'se': se, 'n': n, 'T': T, 'lower': lower, 'upper': upper, 'c': c, 'ok': ok, 'tested': tested,
            'p_adj': p_adj}


def span(n: np.ndarray) -> str:
    """Range of fold counts as text, e.g. '26–42'."""
    return f'{n.min()}' if n.min() == n.max() else f'{n.min()}–{n.max()}'


def intervals(grid: np.ndarray, sig: np.ndarray, unit: str = ' s', fmt: str = 'g', none: str = 'none') -> str:
    """Runs of significant grid points as text, e.g. '11–38 s, 39 s'."""
    out = []
    j = 0
    while j < len(grid):
        if sig[j]:
            k = j
            while k + 1 < len(grid) and sig[k + 1]:
                k += 1
            out.append(f'{grid[j]:{fmt}}–{grid[k]:{fmt}}{unit}' if k > j else f'{grid[j]:{fmt}}{unit}')
            j = k + 1
        else:
            j += 1
    return ', '.join(out) or none
