"""Detector output per record: log-likelihood-ratio increments and per-step annotations.

The per-sample annotation array (32x the step rate) is reduced to what the simulation
reads: the annotation at the last sample of every step (`ann_step`) and the event onset in
steps (`onset`, first annotated sample / L, -1 without event).

Records with an occlusion end exactly at the end of the detection window (onset +
alarm_margin[1]): the recording is extended with synthetic increments (or cut) to that
point. Hence no alarm can start after the window, and an alarm starting anywhere from
onset + alarm_margin[0] to the end of the record is a detection.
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
    LLRDs: np.ndarray               # [n_steps] increments of the calibrated cumulative logit
    lrd: np.ndarray                 # [n_steps] float64, exp(LLRDs): the likelihood-ratio increments
    ann_step: np.ndarray            # [n_steps] bool, annotation at the last sample of each segment
    onset: float                    # first annotated sample / L; -1.0 without event
    extended: np.ndarray            # [n_steps] bool, synthetic post-occlusion steps
    sim_params: Optional[List[float]]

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
    def from_annotations(participant_id, record_id, L, LLRDs_uncalibrated, LLRDs, annotations, extended, sim_params) -> 'DetectionData':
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
        )

    @staticmethod
    def create(recorddata: RecordData, detector, max_latency_steps: float, gen: np.random.Generator) -> 'DetectionData':
        L = recorddata.L
        signals, annotations = recorddata.fetch()

        logits_uncalibrated = detector.logits(signals)                  # [n_steps]
        logits = detector.calibration.apply(logits_uncalibrated)

        # Increments of the cumulative log-odds
        LLRDs_uncalibrated = np.diff(logits_uncalibrated.astype(np.float64), prepend=0.0)
        LLRDs = np.diff(logits.astype(np.float64), prepend=0.0)

        if recorddata.contains_ohca:
            # The record must end at the detection-window end (onset + max_latency_steps). The
            # recording ends with the occlusion, so the rest is synthetic: zero-mean noise with
            # the spread of the observed occlusion increments.
            onset = float(np.flatnonzero(annotations)[0]) / L
            n_total = int(math.floor(onset + max_latency_steps)) + 1
            n_ext = n_total - len(LLRDs)
            segments_positive = np.all(annotations.reshape(-1, L), axis=-1)
            ohca_start = int(np.flatnonzero(segments_positive)[0])
            sim_params = [0.0, float(np.std(LLRDs[ohca_start + 2:]))]
            if n_ext < 0:  # recording continues beyond the window: cut it at the window end
                LLRDs, LLRDs_uncalibrated, annotations = LLRDs[:n_total], LLRDs_uncalibrated[:n_total], annotations[:n_total * L]
                n_ext = 0
            sim = gen.normal(sim_params[0], sim_params[1], n_ext)
            extended = np.concatenate([np.zeros(len(LLRDs), dtype=bool), np.ones(n_ext, dtype=bool)])
            LLRDs = np.concatenate([LLRDs, sim])
            # Uncalibrated increments are the calibrated ones times the temperature
            LLRDs_uncalibrated = np.concatenate([LLRDs_uncalibrated, sim * detector.calibration.T])
            annotations = np.concatenate([annotations, np.ones(n_ext * L, dtype=bool)])
        else:
            extended = np.zeros(len(LLRDs), dtype=bool)
            sim_params = None

        return DetectionData.from_annotations(recorddata.participant_id, recorddata.record_id, L, LLRDs_uncalibrated, LLRDs, annotations, extended, sim_params)

    # ---- persistence --------------------------------------------------------

    def save(self, path: Path, stage_hash: str) -> None:
        meta = {'participant_id': self.participant_id, 'record_id': self.record_id, 'L': self.L, 'onset': self.onset, 'sim_params': self.sim_params}
        cache.save_npz(path, {
            'LLRDs_uncalibrated': self.LLRDs_uncalibrated, 'LLRDs': self.LLRDs, 'ann_step': self.ann_step,
            'extended': self.extended, 'meta': np.array(json.dumps(meta)),
        }, stage_hash)

    @staticmethod
    def load(path: Path, stage_hash: Optional[str] = None) -> 'DetectionData':
        a = cache.load_npz(path, stage_hash)
        meta = json.loads(str(a['meta']))
        return DetectionData(
            participant_id=meta['participant_id'], record_id=record_id_of(meta), L=meta['L'],
            LLRDs_uncalibrated=a['LLRDs_uncalibrated'], LLRDs=a['LLRDs'], lrd=np.exp(a['LLRDs']),
            ann_step=a['ann_step'], onset=meta['onset'], extended=a['extended'], sim_params=meta['sim_params'],
        )
