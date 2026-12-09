"""Robustness analyses: the stored test Pareto sets re-simulated with one modeling assumption changed
(python -m ohca robustness).

Manuscript: Methods, "Sensitivity and robustness analyses"; Results, Table "Robustness analyses".

Nothing is re-tuned: each split's test Pareto set (chosen on validation data in the main run) is re-simulated on its
test participants with the random streams and replications of the main run, with one assumption changed:

  extension_random_walk   the synthetic extension of the sensor evidence after a short occlusion is a random walk
                          (zero-mean increments with the SD of the observed increments) instead of level + noise;
                          same random draws (the 'extend' stream of the main run)
  response_curve_lower    the wearer-response survival function is its lower 95% confidence limit (faster responses),
                          both for the simulated wearer and in EAGP's non-response evidence
  response_curve_upper    ... its upper 95% confidence limit (slower responses)

Per variant, the hypervolume (tier 1), the secondary indicators (tier 2) and the EMSA-FAR vs AA-time slices are tested
as in the main analysis. Outputs: <output_dir>/robustness/<variant>/<split>-<policy>.pkl and
<results_dir>/robustness/<variant>/.
"""
from __future__ import annotations

import math
from dataclasses import replace
from typing import Sequence

import numpy as np
import pandas as pd
import scipy.interpolate

from . import cache, rng
from .config import Config
from .cv import FoldId
from .detection import DetectionData, exact_increments, extend_llr
from .optimization import Pareto
from .pipeline import POLICIES, Pipeline
from .simulation import Evaluator, PackedRecords, UserResponse

VARIANTS = ('extension_random_walk', 'response_curve_lower', 'response_curve_upper')
RESPONSE_COLUMNS = {'response_curve_lower': 'survival_not_auditory_lower',
                    'response_curve_upper': 'survival_not_auditory_upper'}


def response_from_column(cfg: Config, column: str) -> UserResponse:
    """UserResponse built exactly as simulation.UserResponse, from another column of the same CSV."""
    u = UserResponse(cfg.paths.resolve('user_response_file'), cfg.model.delta_t)
    data = pd.read_csv(cfg.paths.resolve('user_response_file'))
    time = data['time'].to_numpy(dtype=np.float64)
    surv = np.minimum.accumulate(data[column].to_numpy(dtype=np.float64))   # a survival curve never rises
    survival = scipy.interpolate.interp1d(time, surv, kind='cubic', bounds_error=False, fill_value=(1, surv[-1]),
                                          assume_sorted=True)
    cdf = 1 - surv
    unique = np.unique(cdf, return_index=True)[1]
    u.icdf_x = np.ascontiguousarray(cdf[unique])
    u.icdf_y = np.ascontiguousarray(time[unique])
    t = np.arange(len(u.sf_table)) * cfg.model.delta_t
    u.sf_table = np.clip(np.asarray(survival(t), dtype=np.float64), 1e-300, None)
    return u


def random_walk_extension(cfg: Config, fold: FoldId, r: DetectionData) -> DetectionData:
    """The record with its synthetic extension replaced by a random walk (records without one are unchanged)."""
    if not r.has_event or not r.extended.any():
        return r
    llr_real = r.LLR[~r.extended]
    post = llr_real[int(math.ceil(r.onset)) + 2:]
    gen = rng.generator(cfg.seed.base_seed, 'extend', fold.r, fold.k, r.participant_id, r.record_id)
    llr = np.concatenate([llr_real, extend_llr(post, int(r.extended.sum()), gen, 'random_walk')])
    d = exact_increments(llr, cfg.onset_probability, 1 / cfg.model.D)
    return replace(r, LLR=llr, LLRDs=d, lrd=np.exp(d))


def simulate(cfg: Config, folds: Sequence[FoldId], variants: Sequence[str] = VARIANTS) -> None:
    """Re-simulate the test Pareto sets of the given folds for each variant (resumable)."""
    main = Pipeline(cfg, progress=False)
    for fold in main.completed_folds(list(folds)):
        records = main.detection_data(fold, main.split(fold).test)
        for variant in variants:
            pipe = Pipeline(cfg, progress=False, variant=variant)
            todo = [p for p in POLICIES if not cache.is_valid(pipe.variant_path(fold, p), pipe.variant_hash())]
            if not todo:
                continue
            recs = [random_walk_extension(cfg, fold, r) for r in records] if variant == 'extension_random_walk' else records
            user = (response_from_column(cfg, RESPONSE_COLUMNS[variant]) if variant in RESPONSE_COLUMNS else
                    UserResponse(cfg.paths.resolve('user_response_file'), cfg.model.delta_t))
            packed = PackedRecords.pack(recs)
            for policy in todo:
                front = main.pareto(fold, 'test', policy)
                ev = Evaluator(cfg, policy, packed, user, Evaluator.stream_key_for(cfg, fold, 'test', policy),
                               cfg.simulation.test_replications)
                cache.save_pickle(pipe.variant_path(fold, policy), Pareto(list(front.pareto_set), ev.evaluate_dicts(front.pareto_set)),
                                  pipe.variant_hash())
            print(f'[{fold.name}] robustness {variant}', flush=True)


def analyze(cfg: Config, folds: Sequence[FoldId], variants: Sequence[str] = VARIANTS) -> None:
    """Tiers 1 and 2 and the EMSA-FAR vs AA-time slices per variant, into <results_dir>/robustness/<variant>/."""
    from . import analysis, slices
    for variant in variants:
        out = cfg.paths.resolve('results_dir') / 'robustness' / variant
        out.mkdir(parents=True, exist_ok=True)
        pipe = Pipeline(cfg, progress=False, variant=variant)
        done = pipe.completed_folds(list(folds))
        if len(done) < 2:
            raise RuntimeError(f'{variant}: fewer than two folds re-simulated')
        cf = analysis.correction_factor(cfg, len(done), len(pipe.participants))
        table = analysis.indicator_table(pipe, done)
        table.to_csv(out / 'indicators_per_fold.csv', index=False)
        print(f'## Robustness: {variant} ({len(done)} folds)')
        print(analysis.confirmatory(cfg, table, done, analysis.TIER1, cf, out, 'tier1_hypervolume',
                                    f'Tier 1: hypervolume (robustness: {variant})'))
        print(analysis.confirmatory(cfg, table, done, analysis.TIER2, cf, out, 'tier2_indicators',
                                    f'Tier 2: secondary indicators, Holm (robustness: {variant})'))
        slices.set_memo(cfg, variant)
        print(slices.far_vs_aa_time(pipe, done, out, analysis.header(cfg, done, cf, f'Tier 3 (robustness: {variant})')))


def run(pipeline: Pipeline, folds: Sequence[FoldId]) -> None:
    simulate(pipeline.config, folds)
    analyze(pipeline.config, folds)
