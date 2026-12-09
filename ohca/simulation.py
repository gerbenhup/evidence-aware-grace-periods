"""Policy simulation: user-response model, packed records and the objective evaluator."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
import pandas as pd
import scipy.interpolate

from . import kernels, rng
from .config import Config
from .detection import DetectionData

POLICY_IDS = {'FDGP': kernels.FDGP, 'EAGP': kernels.EAGP}
OBJECTIVES = ('LA_sensitivity', 'LA_false_alarm_rate', 'EMSA_sensitivity', 'EMSA_false_alarm_rate', 'EMS_response_time')


class UserResponse:
    """Time until the wearer cancels a local alarm, from the response-time survival curve
    (`paths.user_response_file`, column `survival_not_auditory`: tactile and audiotactile alarms).
    Sampled by inverse CDF (linear interpolation over the unique CDF values); EAGP also uses the
    survival table S(t) as "no response yet" evidence."""

    def __init__(self, path: Path, delta_t: float, max_time: float = 10000.0) -> None:
        data = pd.read_csv(path)
        time = data['time'].to_numpy(dtype=np.float64)
        surv = data['survival_not_auditory'].to_numpy(dtype=np.float64)

        survival = scipy.interpolate.interp1d(time, surv, kind='cubic', bounds_error=False, fill_value=(1, surv[-1]), assume_sorted=True)
        cdf = 1 - surv
        unique = np.unique(cdf, return_index=True)[1]
        self.icdf_x = np.ascontiguousarray(cdf[unique])
        self.icdf_y = np.ascontiguousarray(time[unique])

        n = int(max_time / delta_t) + 2
        t = np.arange(n) * delta_t
        self.sf_table = np.clip(np.asarray(survival(t), dtype=np.float64), 1e-300, None)


@dataclass
class PackedRecords:
    """Records concatenated into flat arrays for the kernels."""
    lrd_all: np.ndarray
    ann_all: np.ndarray
    offsets: np.ndarray
    onsets: np.ndarray
    rec_keys: np.ndarray

    @staticmethod
    def pack(records: Sequence[DetectionData]) -> 'PackedRecords':
        if not any(r.has_event for r in records):
            raise ValueError('Record set contains no event: sensitivities are undefined')
        lengths = np.array([r.n_steps for r in records], dtype=np.int64)
        return PackedRecords(
            lrd_all=np.ascontiguousarray(np.concatenate([r.lrd for r in records]), dtype=np.float64),
            ann_all=np.ascontiguousarray(np.concatenate([r.ann_step for r in records]), dtype=np.bool_),
            offsets=np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64),
            onsets=np.array([r.onset for r in records], dtype=np.float64),
            rec_keys=np.array([r.record_key for r in records], dtype=np.uint64),
        )


class Evaluator:
    """Maps decision vectors to the five objectives for one policy on one record set."""

    def __init__(self, config: Config, policy: str, records: PackedRecords, user_response: UserResponse,
                 stream_key: np.uint64, replications: int) -> None:
        self.config = config
        self.policy = policy
        self.policy_id = POLICY_IDS[policy]
        self.variables = list(config.optimization.policies[policy])
        self.records = records
        self.user_response = user_response
        self.stream_key = np.uint64(stream_key)
        self.replications = int(replications)
        self.sm = np.ascontiguousarray(config.stochastic_matrix)
        self.bounds = np.array(config.threshold_bounds, dtype=np.float64)
        self.prior0 = config.stationary_odds
        self.dt = config.model.delta_t
        self.m0, self.m1 = map(float, config.simulation.alarm_margin)

    @staticmethod
    def stream_key_for(config: Config, fold, dataset: str, policy: str) -> np.uint64:
        """Key of the response-time draws. Both policies share the stream (common random numbers):
        the n-th draw on a record in a replication is the same number for FDGP and EAGP."""
        return rng.uint64_key(config.seed.base_seed, 'user', fold.r, fold.k, dataset)

    def params(self, X: np.ndarray) -> np.ndarray:
        X = np.atleast_2d(np.asarray(X, dtype=np.float64))
        P = np.zeros((X.shape[0], 5))
        P[:, :X.shape[1]] = X
        return P

    def stats(self, X: np.ndarray) -> np.ndarray:
        r = self.records
        return kernels.evaluate_batch(
            self.policy_id, self.params(X), r.lrd_all, r.ann_all, r.offsets, r.onsets, r.rec_keys,
            self.prior0, self.sm, self.dt, self.bounds, self.m0, self.m1,
            self.stream_key, self.replications, self.config.simulation.rep_block,
            self.user_response.icdf_x, self.user_response.icdf_y, self.user_response.sf_table,
        )

    def objectives_from_stats(self, S: np.ndarray) -> np.ndarray:
        S = np.atleast_2d(S)
        with np.errstate(invalid='ignore', divide='ignore'):
            la_sens = S[:, 0] / (S[:, 0] + S[:, 1])
            la_far = S[:, 2] / S[:, 6]
            emsa_sens = S[:, 3] / (S[:, 3] + S[:, 4])
            emsa_far = S[:, 5] / S[:, 6]
            # Mean over detected events; undefined (NaN) without any EMS detection
            rt = np.where(S[:, 8] > 0, S[:, 7] / np.maximum(S[:, 8], 1), np.nan)
        return np.column_stack([la_sens, la_far, emsa_sens, emsa_far, rt])

    def evaluate(self, X: np.ndarray) -> np.ndarray:
        """[n, 5] objectives in OBJECTIVES order (natural direction, FAR in alarms/s)."""
        return self.objectives_from_stats(self.stats(X))

    def evaluate_dicts(self, decision_vectors: List[Dict[str, float]]) -> List[Dict[str, float]]:
        if not decision_vectors:
            return []
        X = np.array([[dv[v] for v in self.variables] for dv in decision_vectors])
        return [dict(zip(OBJECTIVES, row)) for row in self.evaluate(X)]
