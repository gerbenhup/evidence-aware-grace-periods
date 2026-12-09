"""Experiment configuration.

`config.json` holds every parameter. It is loaded into typed sections, and a hash per pipeline
stage is derived from the sections and input files the stage depends on. Artifacts carry that
hash (cache.py), so an artifact made with another configuration is never reused.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_ROOT / 'config.json'
THRESHOLD_RANGE = (1e-15, 1e10)   # policy thresholds span this range around the stationary odds


def _build(cls, values: dict):
    names = {f.name for f in fields(cls)}
    unknown = set(values) - names
    missing = names - set(values)
    if unknown or missing:
        raise ValueError(f'{cls.__name__}: unknown keys {sorted(unknown)}, missing keys {sorted(missing)}')
    return cls(**values)


@dataclass(frozen=True)
class Paths:
    data_file: str
    raw_dir: str
    participants_file: str
    user_response_file: str
    output_dir: str
    results_dir: str

    def resolve(self, name: str) -> Path:
        path = Path(getattr(self, name))
        return path if path.is_absolute() else PROJECT_ROOT / path


@dataclass(frozen=True)
class Seed:
    base_seed: int


@dataclass(frozen=True)
class Segmentation:
    """Rules that build dataset.h5 from the raw BECA-S1 data (see segmentation.py)."""
    timezone: str
    post_event_s: float
    min_event_s: float
    min_lead_in_s: float
    anchor_match_s: float
    anchor_exclude_s: float
    min_record_s: float
    min_anchored: float

    def spec(self):
        from .segmentation import Spec
        return Spec(self.post_event_s, self.min_event_s, self.min_lead_in_s, self.anchor_match_s,
                    self.anchor_exclude_s, self.min_record_s)


@dataclass(frozen=True)
class Data:
    L: int  # samples per step (1 s at 32 Hz)


@dataclass(frozen=True)
class CV:
    k: int
    r: int
    n_val: int


@dataclass(frozen=True)
class DetectorConfig:
    dm_trials: int
    ppg_fc: Tuple[float, float]
    acc_fc: float
    sw_window: int
    acc_std_rest_threshold: float
    c_percentile: float
    min_ns: int
    max_ns: int
    batch_size: int
    steps_per_epoch: int
    val_steps: int
    max_epochs: int
    early_stopping_patience: int
    learning_rate: float
    focal_gamma: float
    calibration_batches: int


@dataclass(frozen=True)
class Model:
    lambda_: float
    T: float
    D: float
    delta_t: float
    extension: str     # model of the synthetic LLR after a short occlusion (detection.EXTENSIONS)


@dataclass(frozen=True)
class Simulation:
    alarm_margin: Tuple[float, float]
    replications: int
    test_replications: int
    rep_block: int


@dataclass(frozen=True)
class Objectives:
    minimization: Dict[str, bool]
    clinical_ideal: Dict[str, float]
    clinical_nadir: Dict[str, float]
    far_floor_per_day: float


@dataclass(frozen=True)
class Optimization:
    pop_size: int
    sbx_eta: float
    sbx_prob: float
    pm_eta: float
    patience: int
    threshold: float
    max_evals: int
    pareto_tol: float
    policies: Dict[str, Dict[str, Tuple[float, float]]]


@dataclass(frozen=True)
class Analysis:
    alpha: float
    r2_directions: int
    attainment_grid_points: int
    band_range_s: Tuple[float, float]
    band_step_s: float
    min_feasible_fraction: float


@dataclass(frozen=True)
class Runtime:
    threads: int
    gpu: Optional[int]
    gpu_memory_limit_mb: int


# Config sections and input files each stage depends on, upstream stages included.
_STAGE_SECTIONS = {
    'records':   ['segmentation', 'data'],
    'detector':  ['segmentation', 'data', 'seed', 'cv', 'detector'],
    'detection': ['segmentation', 'data', 'seed', 'cv', 'detector', 'model', 'window_end'],
    'optimize':  ['segmentation', 'data', 'seed', 'cv', 'detector', 'model', 'simulation', 'objectives', 'optimization'],
}
_STAGE_FILES = {
    'records':   ['data_file', 'participants_file'],
    'detector':  ['data_file', 'participants_file'],
    'detection': ['data_file', 'participants_file'],
    'optimize':  ['data_file', 'participants_file', 'user_response_file'],
}
_SECTIONS = {
    'paths': Paths, 'seed': Seed, 'segmentation': Segmentation, 'data': Data, 'cv': CV, 'detector': DetectorConfig, 'model': Model,
    'simulation': Simulation, 'objectives': Objectives, 'optimization': Optimization, 'analysis': Analysis,
    'runtime': Runtime,
}


@dataclass(frozen=True)
class Config:
    paths: Paths
    seed: Seed
    segmentation: Segmentation
    data: Data
    cv: CV
    detector: DetectorConfig
    model: Model
    simulation: Simulation
    objectives: Objectives
    optimization: Optimization
    analysis: Analysis
    runtime: Runtime

    @staticmethod
    def load(path: Optional[Path] = None) -> 'Config':
        with open(path or DEFAULT_CONFIG, 'r', encoding='utf-8') as f:
            raw = json.load(f)
        config = Config(**{name: _build(cls, raw[name]) for name, cls in _SECTIONS.items()})
        objectives = config.objectives
        if not list(objectives.minimization) == list(objectives.clinical_ideal) == list(objectives.clinical_nadir):
            raise ValueError('objectives: minimization, clinical_ideal and clinical_nadir must list the same objectives in the same order')
        return config

    # ---- derived quantities -------------------------------------------------

    @property
    def max_latency_steps(self) -> float:
        """Detection-window end after onset, in steps; records with an arrest end there."""
        return self.simulation.alarm_margin[1] / self.model.delta_t

    @property
    def stationary_odds(self) -> float:
        """O* = pi / r: the prior odds of an arrest at the first step of every record."""
        return self.onset_probability * self.model.D

    @property
    def onset_probability(self) -> float:
        """Probability per step that an arrest starts."""
        return 1 - math.exp(-(self.model.lambda_ * self.model.delta_t) / self.model.T)

    @property
    def threshold_bounds(self) -> Tuple[float, float, float]:
        """(lowest, reference, highest) odds onto which the policy parameters map; the reference is
        the stationary odds of an arrest."""
        so = self.onset_probability / (1 / self.model.D)
        return so * THRESHOLD_RANGE[0], so, so * THRESHOLD_RANGE[1]

    @property
    def stochastic_matrix(self) -> np.ndarray:
        pi = self.onset_probability
        r = 1 / self.model.D
        return np.array([[1 - pi, pi], [r, 1 - r]])

    # ---- stage hashing ------------------------------------------------------

    def stage_hash(self, stage: str) -> str:
        raw = asdict(self)
        payload = {}
        for item in _STAGE_SECTIONS[stage]:
            if item == 'window_end':
                # Detection data depend only on the end of the detection window
                payload[item] = raw['simulation']['alarm_margin'][1]
            elif item == 'cv':
                # Each repetition's partition depends only on its own index
                payload[item] = {k: v for k, v in raw[item].items() if k != 'r'}
            else:
                payload[item] = raw[item]
        for name in _STAGE_FILES[stage]:
            payload[f'file:{name}'] = _file_fingerprint(self.paths.resolve(name))
        blob = json.dumps(payload, sort_keys=True, default=str).encode('utf-8')
        return hashlib.sha256(blob).hexdigest()[:16]


def _file_fingerprint(path: Path) -> str:
    """Content hash for small files; name and size for the large database."""
    if not path.exists():
        raise FileNotFoundError(path)
    size = path.stat().st_size
    if size > 50_000_000:
        return f'{path.name}:{size}'
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]
