"""Tiered comparison of FDGP and EAGP over the repeated K-fold test fronts.

Tier 1  confirmatory: hypervolume, corrected repeated k-fold t-test (single test).
Tier 2  secondary confirmatory: C-metric, R2, IGD+, Epsilon+, Holm across the four.
Tier 3  where in the objective space the policies differ: two-sided simultaneous confidence
        bands in the slices EMSA-FAR vs AA-time, AUC vs AA-time, EMSA-Se vs EMSA-FAR, AA-time
        vs EMSA-Se and LA-Se vs LA-FAR (slices.py).
Sensitivity: tiers 1 and 2 with the objectives normalised to the observed range instead of the
        clinical box.
Descriptive: indicator violins, EAF differences, Pareto fronts of a representative fold.

Tiers 1 and 2: H1 is "EAGP is better" (one-sided).
With a = FDGP and b = EAGP per fold that is mean(a - b) < 0 for hypervolume (higher is
better) and for the C-metric pair (C(FDGP,EAGP) - C(EAGP,FDGP)), and mean(a - b) > 0 for R2,
IGD+ (lower is better) and for the Epsilon+ pair (I(FDGP->EAGP) - I(EAGP->FDGP)).
"""
from __future__ import annotations

import subprocess
from pathlib import Path
from typing import List, Optional, Sequence

import pandas as pd

from . import metrics, plots, slices, stats
from .config import PROJECT_ROOT, Config
from .cv import FoldId
from .pipeline import Pipeline, POLICIES

ALTERNATIVES = {'Hypervolume': 'less', 'C-metric': 'less', 'R2': 'greater', 'IGD+': 'greater', 'Epsilon+': 'greater'}
LABELS = {
    'C-metric': ('C(FDGP,EAGP)', 'C(EAGP,FDGP)'),
    'Epsilon+': ('I(FDGP→EAGP)', 'I(EAGP→FDGP)'),
}
TIER1 = ['Hypervolume']
TIER2 = ['C-metric', 'R2', 'IGD+', 'Epsilon+']


def git_commit() -> str:
    try:
        return subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], cwd=PROJECT_ROOT, capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return 'unknown'


def correction_factor(config: Config, n_folds: int, n_participants: int) -> float:
    n_test = n_participants // config.cv.k
    return stats.corrected_repeated_kfold_factor(n_folds, 1, n_test, n_participants - n_test)


def header(config: Config, folds: Sequence[FoldId], cf: float, title: str) -> List[str]:
    design = config.cv.k * config.cv.r
    lines = [f'# {title}', '',
             f'Folds: {len(folds)} of {design} ({config.cv.r}x repeated {config.cv.k}-fold)'
             + ('' if len(folds) == design else '  [INCOMPLETE DESIGN]'),
             f'Correction factor 1/n_folds + n_test/n_train = {cf:.4g}; df = {len(folds) - 1}',
             f'Config hash (optimize stage): {config.stage_hash("optimize")}; git commit: {git_commit()}',
             f'Replications val/test: {config.simulation.replications}/{config.simulation.test_replications}; '
             f'detection window: onset {config.simulation.alarm_margin[0]:+g} s to onset {config.simulation.alarm_margin[1]:+g} s (= record end)', '']
    return lines


def indicator_table(pipeline: Pipeline, folds: Sequence[FoldId], point_share: bool = False,
                    space: Optional[metrics.ObjectiveSpace] = None) -> pd.DataFrame:
    """Per fold and indicator the values of FDGP (a) and EAGP (b), in the clinical-box space
    unless another space is given."""
    config = pipeline.config
    space = space or metrics.ObjectiveSpace(config)
    weights = metrics.r2_weights(len(space.names), config.analysis.r2_directions)
    rows = []
    for fold in folds:
        A = space.front(pipeline.pareto(fold, 'test', 'FDGP').pareto_front)
        B = space.front(pipeline.pareto(fold, 'test', 'EAGP').pareto_front)
        for name, (va, vb) in metrics.pairwise_indicators(A, B, weights).items():
            rows.append({'fold': fold.name, 'metric': name, 'a': va, 'b': vb})
        if point_share:
            rows.append({'fold': fold.name, 'metric': 'HV max single-point share', 'a': metrics.max_point_share(A), 'b': metrics.max_point_share(B)})
    return pd.DataFrame(rows)


def confirmatory(config: Config, table: pd.DataFrame, folds: Sequence[FoldId], metric_names: List[str], cf: float,
                 output_dir: Path, name: str, title: str) -> str:
    alpha = config.analysis.alpha
    values = {m: table[table.metric == m].set_index('fold').loc[[f.name for f in folds], ['a', 'b']].to_numpy(float) for m in metric_names}

    raw_p = {}
    for m in metric_names:
        _, raw_p[m] = stats.corrected_resampled_ttest(values[m][:, 0], values[m][:, 1], cf, ALTERNATIVES[m])
    holm = dict(zip(metric_names, stats.holm_bonferroni([raw_p[m] for m in metric_names], alpha))) if len(metric_names) > 1 else dict(raw_p)

    lines = header(config, folds, cf, title)
    records = []
    for m in metric_names:
        a, b = values[m][:, 0], values[m][:, 1]
        la, lb = LABELS.get(m, POLICIES)
        (ma, qa1, qa3), (mb, qb1, qb3) = stats.median_quartiles(a), stats.median_quartiles(b)
        mean, lo, hi, se = stats.corrected_mean_ci(a, b, cf)
        p_left, p_right = stats.bayesian_correlated_ttest(a, b, cf)
        p_eagp_better = p_left if ALTERNATIVES[m] == 'less' else p_right
        _, p_perm = stats.paired_permutation_test(a, b, alternative=ALTERNATIVES[m])
        rejected = holm[m] <= alpha
        lines += [
            f'## {m}  (H1: EAGP better, i.e. mean({la} − {lb}) {"<" if ALTERNATIVES[m] == "less" else ">"} 0)',
            f'{la}: median {ma:.4g} (IQR {qa1:.4g}–{qa3:.4g})',
            f'{lb}: median {mb:.4g} (IQR {qb1:.4g}–{qb3:.4g})',
            f'Mean paired difference {la} − {lb}: {mean:.4g} (corrected 95% CI {lo:.4g} to {hi:.4g})',
            f'Corrected repeated k-fold t-test [PRIMARY]: p = {raw_p[m]:.4g}'
            + (f', Holm p = {holm[m]:.4g}' if len(metric_names) > 1 else '') + f' → {"rejected" if rejected else "not rejected"} at α = {alpha}',
            f'Bayesian correlated t-test: P(EAGP better) = {p_eagp_better:.4g}',
            f'Sign-flip permutation test [uncorrected sensitivity check, ignores fold correlation]: p = {p_perm:.4g}',
            '',
        ]
        records.append({'metric': m, 'label_a': la, 'label_b': lb, 'median_a': ma, 'Q1_a': qa1, 'Q3_a': qa3, 'median_b': mb, 'Q1_b': qb1,
                        'Q3_b': qb3, 'diff_mean': mean, 'diff_CI_low': lo, 'diff_CI_high': hi, 'corrected_SE': se,
                        'p_corrected_t': raw_p[m], 'p_holm': holm[m], 'rejected': rejected, 'P_EAGP_better': p_eagp_better,
                        'p_permutation_uncorrected': p_perm, 'n_folds': len(folds)})
    report = '\n'.join(lines)
    (output_dir / f'{name}.txt').write_text(report, encoding='utf-8')
    with pd.ExcelWriter(output_dir / f'{name}.xlsx') as writer:
        pd.DataFrame(records).to_excel(writer, sheet_name='summary', index=False)
        table[table.metric.isin(metric_names)].to_excel(writer, sheet_name='per_fold', index=False)
    return report


def observed_range_sensitivity(pipeline: Pipeline, folds: Sequence[FoldId], cf: float, output_dir: Path) -> str:
    """Sensitivity analysis of tiers 1 and 2: the same tests with the objectives normalised to the
    observed range (minimum and maximum over the non-dominated test fronts of both policies over all
    folds) instead of the clinical box. Writes sensitivity_observed_range_{bounds.txt,
    indicators_per_fold.csv, tier1_hypervolume.*, tier2_indicators.*}."""
    config = pipeline.config
    clinical = metrics.ObjectiveSpace(config)
    space = clinical.observed_range([pipeline.pareto(f, 'test', p).pareto_front for f in folds for p in POLICIES])
    lines = header(config, folds, cf, 'Sensitivity analysis: indicators normalised to the observed range') + [
        'Each objective is rescaled to [0, 1] with the minimum and maximum over the non-dominated test fronts of both policies',
        'over all folds (after the log10(FAR/day + floor) transform and the sign flip), instead of the clinical ideal and nadir.',
        'Hypervolume reference point: the observed worst value per objective. IGD+ reference set and the C-metric and',
        'epsilon+ pairs stay per fold. Tests as in tiers 1 and 2.', '',
        f'{"objective":<24}{"observed best":>14}{"observed worst":>16}{"clinical ideal":>16}{"clinical nadir":>16}']
    observed, box = space.bounds_natural(), clinical.bounds_natural()
    for name in space.names:
        lines.append(f'{name:<24}{observed[name][0]:>14.4g}{observed[name][1]:>16.4g}{box[name][0]:>16.4g}{box[name][1]:>16.4g}')
    lines.append('(sensitivities as fraction, false-alarm rates in alarms/day, AA-time in s)')
    bounds = '\n'.join(lines)
    (output_dir / 'sensitivity_observed_range_bounds.txt').write_text(bounds, encoding='utf-8')
    table = indicator_table(pipeline, folds, space=space)
    table.to_csv(output_dir / 'sensitivity_observed_range_indicators_per_fold.csv', index=False)
    return '\n\n'.join([bounds,
        confirmatory(config, table, folds, TIER1, cf, output_dir, 'sensitivity_observed_range_tier1_hypervolume',
                     'Sensitivity analysis (observed range), tier 1: hypervolume'),
        confirmatory(config, table, folds, TIER2, cf, output_dir, 'sensitivity_observed_range_tier2_indicators',
                     'Sensitivity analysis (observed range), tier 2: secondary indicators (Holm)')])


def violin_figure(table: pd.DataFrame, folds: Sequence[FoldId], metric_names: List[str], output: Path) -> None:
    values = {m: table[table.metric == m].set_index('fold').loc[[f.name for f in folds], ['a', 'b']].to_numpy(float) for m in metric_names}
    plots.metric_violins(values, LABELS, output)


def convergence_table(pipeline: Pipeline, folds: Sequence[FoldId]) -> pd.DataFrame:
    rows = []
    for fold in folds:
        for policy in POLICIES:
            res = pipeline.optimization(fold, policy)
            rows.append({'fold': fold.name, 'policy': policy, 'n_eval': res.n_eval, 'generations': len(res.history),
                         'final_hv': res.final_hv, 'terminated_by': res.terminated_by, 'exec_time_s': res.exec_time,
                         'val_front_size': len(pipeline.pareto(fold, 'val', policy).pareto_set),
                         'test_front_size': len(pipeline.pareto(fold, 'test', policy).pareto_set)})
    return pd.DataFrame(rows)


def run(pipeline: Pipeline, folds: Sequence[FoldId]) -> None:
    config = pipeline.config
    folds = pipeline.completed_folds(list(folds))
    if not folds:
        raise RuntimeError('No completed folds to analyse')
    output_dir = config.paths.resolve('results_dir')
    output_dir.mkdir(parents=True, exist_ok=True)
    cf = correction_factor(config, len(folds), len(pipeline.participants))

    full = indicator_table(pipeline, folds, point_share=True)
    full.to_csv(output_dir / 'indicators_per_fold.csv', index=False)
    table = full[full.metric != 'HV max single-point share']
    convergence_table(pipeline, folds).to_csv(output_dir / 'optimization_per_fold.csv', index=False)
    share = full[full.metric == 'HV max single-point share']
    print(f'Largest single-point share of a test-front hypervolume: FDGP median {share.a.median():.3f} (max {share.a.max():.3f}), '
          f'EAGP median {share.b.median():.3f} (max {share.b.max():.3f})')

    if len(folds) >= 2:
        print(confirmatory(config, table, folds, TIER1, cf, output_dir, 'tier1_hypervolume', 'Tier 1: hypervolume (confirmatory)'))
        print(confirmatory(config, table, folds, TIER2, cf, output_dir, 'tier2_indicators', 'Tier 2: secondary indicators (Holm)'))
        print(observed_range_sensitivity(pipeline, folds, cf, output_dir))
        print(slices.run(pipeline, folds, output_dir, header(config, folds, cf, 'Tier 3')))
        violin_figure(table, folds, TIER1 + TIER2, output_dir / 'indicator_violins')
    else:
        print('Only one completed fold: inferential tiers skipped (indicator table and figures only).')

    plots.eaf_difference_2d([pipeline.pareto(f, 'test', 'FDGP').pareto_front for f in folds],
                            [pipeline.pareto(f, 'test', 'EAGP').pareto_front for f in folds],
                            POLICIES, config.objectives.minimization, output_dir / 'eaf_difference')
    hv = table[table.metric == 'Hypervolume'].set_index('fold')[['a', 'b']].mean(axis=1)
    representative = hv.sort_values().index[len(hv) // 2]
    fold = FoldId.parse(representative)
    fronts = {p: pipeline.pareto(fold, 'test', p).pareto_front for p in POLICIES}
    plots.pareto_slices(fronts, output_dir / 'pareto_fronts_example')

    print(f'Results written to {output_dir} (representative fold for the Pareto fronts: {representative})')
