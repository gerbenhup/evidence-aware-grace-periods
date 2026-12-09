"""Detector output per record: log-likelihood-ratio increments and per-step annotations.

Sensor evidence (appendix D): the calibrated logit minus the log prior odds of the calibration data
is the log-likelihood ratio of all sensor data up to step k, LLR_k (Calibration.llr). The
two-state filter (kernels.py) needs the evidence of step k given the earlier data, which is exact:

    dLLR_k = LLR_k - log[((1 - r) l_{k-1} + r) / ((1 - pi) + pi l_{k-1})],   l_{k-1} = exp(LLR_{k-1}),

with pi the per-step onset probability and r = 1/D (`exact_increments`). With the initial odds
O* = pi / r and no policy evidence the filter then gives O_k = O* l_k exactly.

The per-sample annotation array (32x the step rate) is reduced to what the simulation
reads: the annotation at the last sample of every step (`ann_step`) and the event onset in
steps (`onset`, first annotated sample / L, -1 without event).

Records with an occlusion end exactly at the end of the detection window (onset +
alarm_margin[1]): the recording is extended with synthetic increments (or cut) to that
point. Hence no alarm can start after the window, and an alarm starting anywhere from
onset + alarm_margin[0] to the end of the record is a detection.

The extension continues the cumulative LLR of the occlusion (from its third fully occluded step on,
after the onset transient) with the record's own parameters (`extend_llr`, model.extension):
  level_noise  independent draws around the mean, with the SD (no drift)
  ar1          AR(1) around the mean, starting from the last real value
  random_walk  zero-mean increments with the SD of the observed increments (robustness variant, robustness.py)
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import numpy as np

from . import cache
from .data import RecordData, record_id_of


@dataclass
class DetectionData:
    participant_id: str
    record_id: str
    L: int
    LLRDs_uncalibrated: np.ndarray  # [n_steps] increments of the uncalibrated cumulative logit
    LLRDs: np.ndarray               # [n_steps] exact sensor evidence per step, dLLR_k (see above)
    lrd: np.ndarray                 # [n_steps] float64, exp(LLRDs): the likelihood-ratio increments
    ann_step: np.ndarray            # [n_steps] bool, annotation at the last sample of each segment
    onset: float                    # first annotated sample / L; -1.0 without event
    extended: np.ndarray            # [n_steps] bool, synthetic post-occlusion steps
    sim_params: Optional[List[float]]
    LLR: Optional[np.ndarray] = None  # [n_steps] cumulative sensor LLR (real and extended)

    @property
    def n_steps(self) -> int:
        return len(self.lrd)

    @property
    def has_event(self) -> bool:
        return self.onset >= 0.0

    @property
    def record_key(self) -> int:
        """Integer identity of the record (participant id and numeric record name < 100000),
        used to key its random streams."""
        return int(self.participant_id) * 100000 + int(self.record_id)

    # ---- creation -----------------------------------------------------------

    @staticmethod
    def from_annotations(participant_id, record_id, L, LLRDs_uncalibrated, LLRDs, annotations, extended, sim_params, LLR=None) -> 'DetectionData':
        annotations = np.asarray(annotations)
        n_steps = len(LLRDs)
        if len(annotations) != n_steps * L:
            raise ValueError(f'{participant_id}-{record_id}: {len(annotations)} annotation samples for {n_steps} steps of {L}')
        positive = np.flatnonzero(annotations > 0)
        onset = float(positive[0]) / L if len(positive) else -1.0
        LLRDs = np.asarray(LLRDs, dtype=np.float64)
        return DetectionData(
            participant_id=participant_id, record_id=record_id, L=L,
            LLRDs_uncalibrated=np.asarray(LLRDs_uncalibrated, dtype=np.float64),
            LLRDs=LLRDs,
            lrd=np.exp(LLRDs),
            ann_step=np.ascontiguousarray(annotations[L - 1::L] > 0),
            onset=onset,
            extended=np.asarray(extended, dtype=bool),
            sim_params=None if sim_params is None else [float(v) for v in sim_params],
            LLR=None if LLR is None else np.asarray(LLR, dtype=np.float64),
        )

    @staticmethod
    def create(recorddata: RecordData, detector, max_latency_steps: float, gen: np.random.Generator,
               pi: float, r: float, extension: str) -> 'DetectionData':
        L = recorddata.L
        signals, annotations = recorddata.fetch()

        logits_uncalibrated = detector.logits(signals).astype(np.float64)     # [n_steps]
        cal = detector.calibration
        LLR = cal.llr(logits_uncalibrated)                                   # cumulative sensor LLR

        if recorddata.contains_ohca:
            # The record must end at the detection-window end (onset + max_latency_steps). The
            # recording ends with the occlusion, so the rest is synthetic (see module docstring).
            onset = float(np.flatnonzero(annotations)[0]) / L
            n_total = int(math.floor(onset + max_latency_steps)) + 1
            n_ext = n_total - len(LLR)
            segments_positive = np.all(annotations.reshape(-1, L), axis=-1)
            ohca_start = int(np.flatnonzero(segments_positive)[0])
            post = LLR[ohca_start + 2:]
            sim_params = [float(np.mean(post)), float(np.std(post))]
            if n_ext < 0:  # recording continues beyond the window: cut it at the window end
                LLR, logits_uncalibrated, annotations = LLR[:n_total], logits_uncalibrated[:n_total], annotations[:n_total * L]
                n_ext = 0
            ext = extend_llr(post, n_ext, gen, extension)
            extended = np.concatenate([np.zeros(len(LLR), dtype=bool), np.ones(n_ext, dtype=bool)])
            LLR = np.concatenate([LLR, ext])
            # uncalibrated logit = calibrated logit * T + b
            logits_uncalibrated = np.concatenate([logits_uncalibrated, (ext + cal.C) * cal.T + cal.b])
            annotations = np.concatenate([annotations, np.ones(n_ext * L, dtype=bool)])
        else:
            extended = np.zeros(len(LLR), dtype=bool)
            sim_params = None

        LLRDs = exact_increments(LLR, pi, r)
        LLRDs_uncalibrated = np.diff(logits_uncalibrated, prepend=0.0)
        return DetectionData.from_annotations(recorddata.participant_id, recorddata.record_id, L, LLRDs_uncalibrated, LLRDs,
                                              annotations, extended, sim_params, LLR)

    # ---- persistence --------------------------------------------------------

    def save(self, path: Path, stage_hash: str) -> None:
        meta = {'participant_id': self.participant_id, 'record_id': self.record_id, 'L': self.L, 'onset': self.onset, 'sim_params': self.sim_params}
        cache.save_npz(path, {
            'LLRDs_uncalibrated': self.LLRDs_uncalibrated, 'LLRDs': self.LLRDs, 'ann_step': self.ann_step,
            'extended': self.extended, 'LLR': self.LLR, 'meta': np.array(json.dumps(meta)),
        }, stage_hash)

    @staticmethod
    def load(path: Path, stage_hash: Optional[str] = None) -> 'DetectionData':
        a = cache.load_npz(path, stage_hash)
        meta = json.loads(str(a['meta']))
        return DetectionData(
            participant_id=meta['participant_id'], record_id=record_id_of(meta), L=meta['L'],
            LLRDs_uncalibrated=a['LLRDs_uncalibrated'], LLRDs=a['LLRDs'], lrd=np.exp(a['LLRDs']),
            ann_step=a['ann_step'], onset=meta['onset'], extended=a['extended'], sim_params=meta['sim_params'],
            LLR=a['LLR'] if 'LLR' in a else None,
        )


def exact_increments(LLR: np.ndarray, pi: float, r: float) -> np.ndarray:
    """dLLR_k = LLR_k - log[((1 - r) l_{k-1} + r) / ((1 - pi) + pi l_{k-1})], with LLR_{-1} = 0,
    in log space (no underflow for very negative LLR)."""
    LLR = np.asarray(LLR, dtype=np.float64)
    prev = np.concatenate([[0.0], LLR[:-1]])
    log_num = np.logaddexp(math.log1p(-r) + prev, math.log(r))
    log_den = np.logaddexp(math.log1p(-pi), math.log(pi) + prev)
    return LLR - (log_num - log_den)


EXTENSIONS = ('level_noise', 'ar1', 'random_walk')


def extend_llr(post: np.ndarray, n: int, gen: np.random.Generator, model: str) -> np.ndarray:
    """n synthetic values of the cumulative LLR after the real occlusion part `post` (the steps
    after the onset transient), with parameters fitted on `post` only."""
    post = np.asarray(post, dtype=np.float64)
    if n <= 0:
        return np.empty(0)
    mean, sd = float(np.mean(post)), float(np.std(post))
    if model == 'level_noise':
        return gen.normal(mean, sd, n)
    if model == 'random_walk':
        return post[-1] + np.cumsum(gen.normal(0.0, float(np.std(np.diff(post))), n))
    if model == 'ar1':
        d = post - mean
        phi = float(np.clip(np.dot(d[1:], d[:-1]) / max(np.dot(d, d), 1e-300), -0.99, 0.99))
        eps = gen.normal(0.0, sd * math.sqrt(1 - phi ** 2), n)
        out, x = np.empty(n), post[-1] - mean
        for i in range(n):
            x = phi * x + eps[i]
            out[i] = mean + x
        return out
    raise ValueError(f'unknown extension model {model!r} (use one of {EXTENSIONS})')
