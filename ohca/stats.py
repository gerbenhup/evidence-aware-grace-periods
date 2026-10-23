"""Statistics for paired comparisons over repeated K-fold cross-validation."""
from __future__ import annotations

from typing import Tuple

import numpy as np
import scipy.stats
import statsmodels.stats.multitest


def corrected_repeated_kfold_factor(k: int, r: int, n_test: int, n_train: int) -> float:
    """Variance correction for the r x k fold differences (Nadeau & Bengio, 2003; Bouckaert
    & Frank, 2004): Var(mean) is estimated by (1/(k*r) + n_test/n_train) * s^2.

    n_train counts every participant the compared models learn from: the detector
    training set and the policy validation set."""
    return 1.0 / (k * r) + n_test / n_train


def _diffs(a, b) -> np.ndarray:
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    if d.ndim != 1 or len(d) < 2:
        raise ValueError('Need at least two paired fold results')
    return d


def corrected_se(a, b, correction_factor: float) -> float:
    return float(np.sqrt(correction_factor * np.var(_diffs(a, b), ddof=1)))


def corrected_resampled_ttest(a, b, correction_factor: float, alternative: str = 'two-sided') -> Tuple[float, float]:
    """Corrected repeated k-fold t-test on the paired fold differences d = a - b.

    t = mean(d) / sqrt(correction_factor * s_d^2) with df = n_folds - 1. 'less' tests
    H1: mean(a - b) < 0, 'greater' H1: mean(a - b) > 0."""
    d = _diffs(a, b)
    se = corrected_se(a, b, correction_factor)
    df = len(d) - 1
    mean = float(np.mean(d))
    if se == 0.0:
        t_stat = 0.0 if mean == 0.0 else np.copysign(np.inf, mean)
    else:
        t_stat = mean / se
    if alternative == 'less':
        p = scipy.stats.t.cdf(t_stat, df)
    elif alternative == 'greater':
        p = scipy.stats.t.sf(t_stat, df)
    elif alternative == 'two-sided':
        p = 2 * scipy.stats.t.sf(abs(t_stat), df)
    else:
        raise ValueError(f'Unknown alternative {alternative!r}')
    return float(t_stat), float(p)


def corrected_mean_ci(a, b, correction_factor: float, confidence: float = 0.95) -> Tuple[float, float, float, float]:
    """Mean paired difference with its two-sided corrected confidence interval.
    Returns (mean, low, high, corrected SE)."""
    d = _diffs(a, b)
    se = corrected_se(a, b, correction_factor)
    margin = scipy.stats.t.ppf(1 - (1 - confidence) / 2, df=len(d) - 1) * se
    mean = float(np.mean(d))
    return mean, mean - margin, mean + margin, se


def bayesian_correlated_ttest(a, b, correction_factor: float) -> Tuple[float, float]:
    """Bayesian correlated t-test (Corani & Benavoli, 2015) with the same corrected variance.

    The posterior of mu = E[a - b] is Student-t(df = n - 1, loc = mean(d), scale = SE).
    Returns (P(mu < 0), P(mu > 0))."""
    d = _diffs(a, b)
    se = corrected_se(a, b, correction_factor)
    df = len(d) - 1
    mean = float(np.mean(d))
    if se == 0.0:
        return float(mean < 0), float(mean > 0)
    return float(scipy.stats.t.cdf(-mean / se, df)), float(scipy.stats.t.sf(-mean / se, df))


def paired_permutation_test(a, b, n_resamples: int = 100_000, alternative: str = 'two-sided', seed: int = 0) -> Tuple[float, float]:
    """Sign-flip permutation test on the mean paired difference. It treats folds as
    independent and is therefore anti-conservative under cross-validation; reported only as
    an explicitly labelled, uncorrected sensitivity check."""
    result = scipy.stats.permutation_test(
        data=(np.asarray(a, dtype=float), np.asarray(b, dtype=float)),
        statistic=lambda x, y, axis: np.mean(x - y, axis=axis),
        permutation_type='samples', n_resamples=n_resamples, alternative=alternative, random_state=seed,
    )
    return float(result.statistic), float(result.pvalue)


def holm_bonferroni(p_values, alpha: float = 0.05) -> np.ndarray:
    return statsmodels.stats.multitest.multipletests(np.asarray(p_values, dtype=float), alpha, method='holm')[1]


def median_quartiles(c) -> Tuple[float, float, float]:
    q1, median, q3 = np.percentile(np.asarray(c, dtype=float), [25, 50, 75])
    return float(median), float(q1), float(q3)
