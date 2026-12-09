"""Tiered comparison of FDGP and EAGP over the repeated K-fold test fronts.

Tier 1  confirmatory: hypervolume, corrected repeated k-fold t-test (single test).
Tier 2  secondary confirmatory: C-metric, R2, IGD+, Epsilon+, Holm across the four.
Tier 3  where in the objective space the policies differ: two-sided simultaneous confidence
        bands in the slices EMSA-FAR vs AA-time, EMSA-Se vs EMSA-FAR, AA-time vs EMSA-Se and
        LA-Se vs LA-FAR (slices.py).
Sensitivity: tiers 1 and 2 with the objectives normalised to the observed range instead of the
        clinical box.
Descriptive: EAF differences (plots.eaf_difference_2d).

Tiers 1 and 2: H1 is "EAGP is better" (one-sided).
With a = FDGP and b = EAGP per fold that is mean(a - b) < 0 for hypervolume (higher is
better) and for the C-metric pair (C(FDGP,EAGP) - C(EAGP,FDGP)), and mean(a - b) > 0 for R2,
IGD+ (lower is better) and for the Epsilon+ pair (I(FDGP->EAGP) - I(EAGP->FDGP)).
"""
from __future__ import annotations

import pickle
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import List, Optional, Sequence

import numpy as np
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


def test_front(pipeline: Pipeline, fold: FoldId, policy: str) -> List[dict]:
    """Test front restricted to the clinical box (metrics.in_clinical_box)."""
    return metrics.box_front(pipeline.config, pipeline.pareto(fold, 'test', policy).pareto_front)


def box_filter_report(pipeline: Pipeline, folds: Sequence[FoldId], output_dir: Path) -> str:
    """How many test points the clinical-box filter removes, per policy (aggregate)."""
    config = pipeline.config
    lines = ['Test-front points outside the clinical box (removed before all summary indicators and the EAF)', '']
    nadir_far = config.objectives.clinical_nadir['EMSA_false_alarm_rate']
    for policy in POLICIES:
        total = removed = no_ems = folds_hit = 0
        for fold in folds:
            front = pipeline.pareto(fold, 'test', policy).pareto_front
            keep = metrics.in_clinical_box(config, front)
            total += len(front)
            removed += int((~keep).sum())
            no_ems += sum(1 for ov in front if not np.isfinite(ov['EMS_response_time']))
            folds_hit += int((~keep).any())
        lines.append(f'{policy}: {removed} of {total} test points removed ({100 * removed / max(total, 1):.2f}%) in {folds_hit} of '
                     f'{len(folds)} folds; of these {no_ems} without any EMS detection on test data (EMS-alert time undefined)')
    lines.append(f'(clinical box: sensitivities 0-1, false-alarm rates 0-{nadir_far * 86400:g}/day, EMS-alert time '
                 f'{config.objectives.clinical_ideal["EMS_response_time"]:g} to {config.objectives.clinical_nadir["EMS_response_time"]:g} s)')
    text = '\n'.join(lines)
    (output_dir / 'clinical_box_filter.txt').write_text(text, encoding='utf-8')
    return text


def indicator_table(pipeline: Pipeline, folds: Sequence[FoldId], space: Optional[metrics.ObjectiveSpace] = None) -> pd.DataFrame:
    """Per fold and indicator the values of FDGP (a) and EAGP (b), in the clinical-box space
    unless another space is given."""
    config = pipeline.config
    space = space or metrics.ObjectiveSpace(config)
    args = [(config, pipeline.variant, f'{f.r}:{f.k}', space) for f in folds]
    with ProcessPoolExecutor(max_workers=min(32, len(args))) as pool:   # one split per task; same values as in turn
        rows = [r for part in pool.map(_fold_indicators, args) for r in part]
    return pd.DataFrame(rows)


def _fold_indicators(args) -> List[dict]:
    """Indicators of one split (memoised on disk: key = split and space)."""
    config, variant, fold_text, space = args
    slices.set_memo(config, variant)

    def compute():
        pipeline = Pipeline(config, progress=False, variant=variant)
        fold = FoldId.parse(fold_text)
        weights = metrics.r2_weights(len(space.names), config.analysis.r2_directions)
        A = space.front(test_front(pipeline, fold, POLICIES[0]))
        B = space.front(test_front(pipeline, fold, POLICIES[1]))
        rows = [{'fold': fold.name, 'metric': name, 'a': va, 'b': vb}
                for name, (va, vb) in metrics.pairwise_indicators(A, B, weights).items()]
        return rows
    return slices._memo('indicators', (fold_text, pickle.dumps(space, protocol=4), config.analysis.r2_directions), compute)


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
        rejected = holm[m] <= alpha
        lines += [
            f'## {m}  (H1: EAGP better, i.e. mean({la} − {lb}) {"<" if ALTERNATIVES[m] == "less" else ">"} 0)',
            f'{la}: median {ma:.4g} (IQR {qa1:.4g}–{qa3:.4g})',
            f'{lb}: median {mb:.4g} (IQR {qb1:.4g}–{qb3:.4g})',
            f'Mean paired difference {la} − {lb}: {mean:.4g} (corrected 95% CI {lo:.4g} to {hi:.4g})',
            f'Corrected repeated k-fold t-test: p = {raw_p[m]:.4g}'
            + (f', Holm p = {holm[m]:.4g}' if len(metric_names) > 1 else '') + f' → {"rejected" if rejected else "not rejected"} at α = {alpha}',
            '',
        ]
        records.append({'metric': m, 'label_a': la, 'label_b': lb, 'median_a': ma, 'Q1_a': qa1, 'Q3_a': qa3, 'median_b': mb, 'Q1_b': qb1,
                        'Q3_b': qb3, 'diff_mean': mean, 'diff_CI_low': lo, 'diff_CI_high': hi, 'corrected_SE': se,
                        'p_corrected_t': raw_p[m], 'p_holm': holm[m], 'rejected': rejected, 'n_folds': len(folds)})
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
    try:
        space = clinical.observed_range([test_front(pipeline, f, p) for f in folds for p in POLICIES])
    except ValueError as e:   # an objective without spread over all fronts: nothing to normalise to
        return f'Sensitivity analysis (observed range) not computed: {e}'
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


def _eaf_task(args) -> None:
    """EAF-difference figure in its own process (runs next to the tiers)."""
    config, variant, fold_texts, output_dir = args
    pipeline = Pipeline(config, progress=False, variant=variant)
    folds = [FoldId.parse(f) for f in fold_texts]
    plots.eaf_difference_2d([test_front(pipeline, f, POLICIES[0]) for f in folds],
                            [test_front(pipeline, f, POLICIES[1]) for f in folds],
                            POLICIES, config.objectives.minimization, output_dir / 'eaf_difference')


def run(pipeline: Pipeline, folds: Sequence[FoldId]) -> None:
    config = pipeline.config
    folds = pipeline.completed_folds(list(folds))
    if not folds:
        raise RuntimeError('No completed folds to analyse')
    output_dir = config.paths.resolve('results_dir')
    output_dir.mkdir(parents=True, exist_ok=True)
    cf = correction_factor(config, len(folds), len(pipeline.participants))
    eaf_pool = ProcessPoolExecutor(max_workers=1)
    eaf_job = eaf_pool.submit(_eaf_task, (config, pipeline.variant, [f'{f.r}:{f.k}' for f in folds], output_dir))

    print(box_filter_report(pipeline, folds, output_dir))
    table = indicator_table(pipeline, folds)
    table.to_csv(output_dir / 'indicators_per_fold.csv', index=False)

    if len(folds) >= 2:
        print(confirmatory(config, table, folds, TIER1, cf, output_dir, 'tier1_hypervolume', 'Tier 1: hypervolume (confirmatory)'))
        print(confirmatory(config, table, folds, TIER2, cf, output_dir, 'tier2_indicators', 'Tier 2: secondary indicators (Holm)'))
        print(observed_range_sensitivity(pipeline, folds, cf, output_dir))
        print(slices.run(pipeline, folds, output_dir, header(config, folds, cf, 'Tier 3')))
    else:
        print('Only one completed fold: inferential tiers skipped (indicator table and figures only).')

    eaf_job.result()
    eaf_pool.shutdown()
    print(f'Results written to {output_dir}')
