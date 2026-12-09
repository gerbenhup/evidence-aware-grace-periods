"""Pipeline stages per cross-validation fold.

    participants  anonymised participant table            paths.participants_file, output/id_map.json
    records    all participants, all records            output/records/<pid>-<record>.npz
    detect     per fold: dm_trials detector candidates, output/folds/rRR-kK/detector-<m>/
               best by (fixed) validation loss,        .../detector-best.json
               detection data for val + test records   .../detection/<pid>-<record>.npz
    optimize   per fold and policy: optimisation on    .../opt-<policy>.pkl
               val, Pareto set, re-evaluation on test  .../pareto-{val,test}-<policy>.pkl

Every artifact is stamped with the configuration hash of its stage (see cache.py).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd

from . import cache, rng
from .config import Config
from .cv import FoldId, FoldSplit, fold_dir, get_split
from .data import create_records, load_participants, load_records, record_ids
from .detection import DetectionData
from .optimization import OptimizationResult, Pareto, optimize, pareto_from_history, pareto_on_records
from .simulation import Evaluator, PackedRecords, UserResponse

# Order matters: every comparison is EAGP (second) against FDGP (first).
POLICIES = ('FDGP', 'EAGP')


class Pipeline:

    def __init__(self, config: Config, progress: bool = True, variant: Optional[str] = None) -> None:
        """variant: a robustness variant (robustness.VARIANTS) whose re-simulated test fronts replace the main ones."""
        self.config = config
        self.progress = progress
        self.variant = variant
        self.participants: pd.DataFrame = load_participants(config.paths.resolve('participants_file'))

    # ---- paths --------------------------------------------------------------

    def fold_dir(self, fold: FoldId) -> Path:
        return fold_dir(self.config, fold)

    def detection_path(self, fold: FoldId, pid: str, record_id: str) -> Path:
        return self.fold_dir(fold) / 'detection' / f'{pid}-{record_id}.npz'

    def optimization_path(self, fold: FoldId, policy: str) -> Path:
        return self.fold_dir(fold) / f'opt-{policy}.pkl'

    def pareto_path(self, fold: FoldId, dataset: str, policy: str) -> Path:
        return self.fold_dir(fold) / f'pareto-{dataset}-{policy}.pkl'

    def split(self, fold: FoldId) -> FoldSplit:
        return get_split(self.config, self.participants, fold)

    # ---- stages -------------------------------------------------------------

    def records(self) -> None:
        create_records(self.config, self.participants, self.progress)

    def detect(self, fold: FoldId, n_candidates: Optional[int] = None) -> None:
        """Train detector.dm_trials candidates (or n_candidates; extra candidates use the next
        seeds), keep the one with the lowest validation loss and write the detection data."""
        from .detector import Detector
        cfg = self.config
        split = self.split(fold)
        detector_hash = cfg.stage_hash('detector')
        detection_hash = cfg.stage_hash('detection')
        base = cfg.seed.base_seed

        needed = [(pid, rid) for pid in split.val + split.test for rid in record_ids(cfg, pid)]
        if all(cache.is_valid(self.detection_path(fold, pid, rid), detection_hash) for pid, rid in needed):
            return

        train_records = load_records(cfg, list(split.train))
        val_records = load_records(cfg, list(split.val))
        val_losses = []
        for m in range(n_candidates or cfg.detector.dm_trials):
            directory = self.fold_dir(fold) / f'detector-{m}'
            if not Detector.exists(directory, detector_hash):
                detector = Detector.train(
                    cfg, train_records, val_records,
                    seed=rng.int_seed(base, 'detector', fold.r, fold.k, m),
                    val_seed=rng.int_seed(base, 'val_batches', fold.r, fold.k),
                    calibration_seed=rng.int_seed(base, 'calibration', fold.r, fold.k, m),
                    progress=self.progress,
                )
                detector.save(directory, detector_hash)
                del detector
                _release()
            val_losses.append(float(min(Detector.read_meta(directory)['history']['val_loss'])))

        best = int(np.argmin(val_losses))
        (self.fold_dir(fold) / 'detector-best.json').write_text(json.dumps({'best': best, 'val_losses': val_losses}, indent=2), encoding='utf-8')

        detector = Detector.load(self.fold_dir(fold) / f'detector-{best}', detector_hash)
        records = load_records(cfg, list(split.val + split.test))
        for record in records:
            path = self.detection_path(fold, record.participant_id, record.record_id)
            if cache.is_valid(path, detection_hash):
                continue
            gen = rng.generator(base, 'extend', fold.r, fold.k, record.participant_id, record.record_id)
            DetectionData.create(record, detector, cfg.max_latency_steps, gen, cfg.onset_probability, 1 / cfg.model.D,
                                 cfg.model.extension).save(path, detection_hash)
        del detector
        _release()

    def detection_data(self, fold: FoldId, participant_ids) -> List[DetectionData]:
        stage_hash = self.config.stage_hash('detection')
        return [DetectionData.load(self.detection_path(fold, pid, rid), stage_hash) for pid in participant_ids for rid in record_ids(self.config, pid)]

    def evaluator(self, fold: FoldId, dataset: str, policy: str, records: Optional[List[DetectionData]] = None) -> Evaluator:
        cfg = self.config
        split = self.split(fold)
        records = records if records is not None else self.detection_data(fold, split[dataset])
        replications = cfg.simulation.replications if dataset == 'val' else cfg.simulation.test_replications
        return Evaluator(cfg, policy, PackedRecords.pack(records),
                         UserResponse(cfg.paths.resolve('user_response_file'), cfg.model.delta_t),
                         Evaluator.stream_key_for(cfg, fold, dataset, policy), replications)

    def optimize(self, fold: FoldId) -> None:
        cfg = self.config
        stage_hash = cfg.stage_hash('optimize')
        split = self.split(fold)
        val_records = self.detection_data(fold, split.val)
        test_records = self.detection_data(fold, split.test)
        seed = rng.int_seed(cfg.seed.base_seed, 'pymoo', fold.r, fold.k)  # identical for both policies

        for policy in POLICIES:
            opt_path = self.optimization_path(fold, policy)
            if cache.is_valid(opt_path, stage_hash):
                result = cache.load_pickle(opt_path)
            else:
                result = optimize(cfg, self.evaluator(fold, 'val', policy, val_records), seed, self.progress)
                cache.save_pickle(opt_path, result, stage_hash, {'n_eval': result.n_eval, 'terminated_by': result.terminated_by,
                                                                 'exec_time_s': round(result.exec_time, 1), 'final_hv': result.final_hv})
            val_path = self.pareto_path(fold, 'val', policy)
            if cache.is_valid(val_path, stage_hash):
                pareto_val = cache.load_pickle(val_path)
            else:
                pareto_val = pareto_from_history(cfg, result)
                cache.save_pickle(val_path, pareto_val, stage_hash, {'size': len(pareto_val.pareto_set)})
            test_path = self.pareto_path(fold, 'test', policy)
            if not cache.is_valid(test_path, stage_hash):
                pareto_test = pareto_on_records(cfg, self.evaluator(fold, 'test', policy, test_records), pareto_val.pareto_set)
                cache.save_pickle(test_path, pareto_test, stage_hash, {'size': len(pareto_test.pareto_set)})

    # ---- results ------------------------------------------------------------

    def variant_path(self, fold: FoldId, policy: str) -> Path:
        """Test front of a robustness variant."""
        return self.config.paths.resolve('output_dir') / 'robustness' / self.variant / f'{fold.name}-{policy}.pkl'

    def variant_hash(self) -> str:
        return f'{self.config.stage_hash("optimize")}-{self.variant}'

    def completed_folds(self, folds: List[FoldId]) -> List[FoldId]:
        stage_hash = self.config.stage_hash('optimize')
        done = [f for f in folds if all(cache.is_valid(self.pareto_path(f, 'test', p), stage_hash) for p in POLICIES)]
        if self.variant:
            done = [f for f in done if all(cache.is_valid(self.variant_path(f, p), self.variant_hash()) for p in POLICIES)]
        return done

    def pareto(self, fold: FoldId, dataset: str, policy: str) -> Pareto:
        if dataset == 'test' and self.variant:
            return cache.load_pickle(self.variant_path(fold, policy), self.variant_hash())
        return cache.load_pickle(self.pareto_path(fold, dataset, policy), self.config.stage_hash('optimize'))

    def optimization(self, fold: FoldId, policy: str) -> OptimizationResult:
        return cache.load_pickle(self.optimization_path(fold, policy), self.config.stage_hash('optimize'))


def _release() -> None:
    """Free TensorFlow memory between detectors."""
    import gc
    from .detector import tensorflow
    tensorflow().keras.backend.clear_session()
    gc.collect()
