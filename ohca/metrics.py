"""Pareto-front quality indicators on one fixed, clinically anchored objective space.

All indicators (and the optimizer's delta-hypervolume termination) use the same space:

* false-alarm rates are mapped to log10(FAR [alarms/day] + floor), with the floor
  `objectives.far_floor_per_day` (0.001/day). The floor keeps a rate of zero finite and is
  about three times the rate resolution of a test fold (one false alarm in one of 100
  replications of 25-36 days of test monitoring: 2.8-4.0e-4/day), so lower rates stay
  distinguishable without one chance event dominating;
* objectives are sign-flipped to minimisation and normalised with the fixed
  `clinical_ideal` (-> 0) and `clinical_nadir` (-> 1) from the configuration, never with
  min/max pooled over folds, so a fold's score never depends on the other folds.

Hypervolume uses the normalised nadir (the clinical constraint box) as reference point.

Test fronts are the validation Pareto sets re-evaluated on test data, so a few test points can
fall outside the clinical box (or have no EMS detection, so no EMS-alert time). Every summary
indicator and the EAF use only the test points inside the box (`in_clinical_box`).

Sensitivity analysis (ObjectiveSpace.observed_range): the same transform, but each objective is
rescaled with the minimum and maximum over the non-dominated test fronts of both policies over
all folds instead of the clinical ideal and nadir.
"""
from __future__ import annotations

import copy
from typing import Dict, List, Sequence

import hvwfg
import numpy as np
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting

from .config import Config

SECONDS_PER_DAY = 86400.0
FAR_OBJECTIVES = ('LA_false_alarm_rate', 'EMSA_false_alarm_rate')


class ObjectiveSpace:

    def __init__(self, config: Config) -> None:
        self.names: List[str] = list(config.objectives.minimization)
        self.signs = np.array([1.0 if config.objectives.minimization[n] else -1.0 for n in self.names])
        self.floor = config.objectives.far_floor_per_day
        ideal = self._transform_raw(np.array([[config.objectives.clinical_ideal[n] for n in self.names]]))[0]
        nadir = self._transform_raw(np.array([[config.objectives.clinical_nadir[n] for n in self.names]]))[0]
        self.ideal = ideal * self.signs
        self.nadir = nadir * self.signs
        self.ranges = self.nadir - self.ideal
        if np.any(self.ranges <= 0):
            raise ValueError('clinical_nadir must be worse than clinical_ideal on every objective')

    def minimized(self, pareto_front: Sequence[Dict[str, float]]) -> np.ndarray:
        """List of objective dicts -> transformed, sign-flipped (not yet normalised) array."""
        F = np.array([[ov[n] for n in self.names] for ov in pareto_front], dtype=float).reshape(-1, len(self.names))
        return self._transform_raw(F) * self.signs

    def observed_range(self, fronts: Sequence[Sequence[Dict[str, float]]]) -> 'ObjectiveSpace':
        """Copy of this space normalised with the observed range instead of the clinical box: per
        objective the minimum (-> 0) and maximum (-> 1) over the non-dominated subsets of the
        given fronts (in the transformed, sign-flipped space)."""
        union = np.vstack([non_dominated(self.minimized(f)) for f in fronts if len(f)])
        space = copy.copy(self)
        space.ideal, space.nadir = union.min(0), union.max(0)
        space.ranges = space.nadir - space.ideal
        if np.any(space.ranges <= 0):
            raise ValueError('observed range is empty for an objective')
        return space

    def bounds_natural(self) -> Dict[str, tuple]:
        """(best, worst) per objective in natural units (sensitivity as fraction, FAR in alarms/day, AA-time in s)."""
        out = {}
        for i, name in enumerate(self.names):
            best, worst = self.ideal[i] * self.signs[i], self.nadir[i] * self.signs[i]
            if name in FAR_OBJECTIVES:
                best, worst = 10 ** best - self.floor, 10 ** worst - self.floor
            out[name] = (float(best), float(worst))
        return out

    def _transform_raw(self, F: np.ndarray) -> np.ndarray:
        F = np.array(F, dtype=float, copy=True)
        for i, name in enumerate(self.names):
            if name in FAR_OBJECTIVES:
                per_day = np.maximum(F[:, i], 0.0) * SECONDS_PER_DAY
                F[:, i] = np.log10(per_day + self.floor)
        return F

    def normalize(self, F: np.ndarray) -> np.ndarray:
        """Natural-direction objective rows (FAR in alarms/s) -> normalised minimisation space."""
        F = np.atleast_2d(np.asarray(F, dtype=float))
        if F.size == 0:
            return np.empty((0, len(self.names)))
        return (self._transform_raw(F) * self.signs - self.ideal) / self.ranges

    def normalize_minimized(self, F_min: np.ndarray) -> np.ndarray:
        """Sign-flipped (pymoo 'F') rows -> normalised space."""
        F_min = np.atleast_2d(np.asarray(F_min, dtype=float))
        return self.normalize(F_min * self.signs)

    def front(self, pareto_front: Sequence[Dict[str, float]]) -> np.ndarray:
        """List of objective dicts -> normalised array."""
        return self.normalize(np.array([[ov[n] for n in self.names] for ov in pareto_front], dtype=float).reshape(-1, len(self.names)))


def in_clinical_box(config: Config, pareto_front: Sequence[Dict[str, float]]) -> np.ndarray:
    """Per point: all objectives finite and between the clinical ideal and nadir (inclusive)."""
    names = list(config.objectives.minimization)
    F = np.array([[ov[n] for n in names] for ov in pareto_front], dtype=float).reshape(-1, len(names))
    lo = np.array([min(config.objectives.clinical_ideal[n], config.objectives.clinical_nadir[n]) for n in names])
    hi = np.array([max(config.objectives.clinical_ideal[n], config.objectives.clinical_nadir[n]) for n in names])
    with np.errstate(invalid='ignore'):
        return np.all(np.isfinite(F) & (F >= lo) & (F <= hi), axis=1)


def box_front(config: Config, pareto_front: Sequence[Dict[str, float]]) -> List[Dict[str, float]]:
    keep = in_clinical_box(config, pareto_front)
    return [ov for ov, k in zip(pareto_front, keep) if k]


def non_dominated(A: np.ndarray) -> np.ndarray:
    if len(A) == 0:
        return A
    return A[NonDominatedSorting().do(A, only_non_dominated_front=True)]


def hypervolume(A: np.ndarray) -> float:
    """Hypervolume dominated within the unit box (reference point = normalised nadir).
    Points outside the box (e.g. a test evaluation exceeding a clinical limit) contribute
    nothing and are removed before calling WFG."""
    if len(A) == 0:
        return 0.0
    A = A[np.all(A < 1.0, axis=1)]
    if len(A) == 0:
        return 0.0
    A = np.maximum(A, 0.0)
    return float(hvwfg.wfg(np.ascontiguousarray(non_dominated(A), dtype=np.float64), np.ones(A.shape[1])))


def r2(A: np.ndarray, weights: np.ndarray) -> float:
    """R2 indicator with the weighted Chebyshev utility towards the ideal point (origin)."""
    if len(A) == 0:
        return float('nan')
    return float(np.mean(np.min(np.max(weights[:, None, :] * A[None, :, :], axis=2), axis=1)))


def r2_weights(n_objectives: int, n_directions: int, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).dirichlet(np.ones(n_objectives), size=n_directions)


def igd_plus(A: np.ndarray, reference: np.ndarray) -> float:
    if len(A) == 0:
        return float('nan')
    d = np.sqrt(np.sum(np.maximum(A[:, None, :] - reference[None, :, :], 0.0) ** 2, axis=2))
    return float(np.mean(np.min(d, axis=0)))


def epsilon_plus(A: np.ndarray, B: np.ndarray) -> float:
    """Additive epsilon indicator I(A -> B) = max_b min_a max_i (a_i - b_i): how far A must
    be shifted to weakly dominate every point of B (smaller is better for A)."""
    if len(A) == 0 or len(B) == 0:
        return float('nan')
    return float(np.max(np.min(np.max(A[:, None, :] - B[None, :, :], axis=2), axis=0)))


def coverage(A: np.ndarray, B: np.ndarray) -> float:
    """Zitzler's C-metric C(A, B): fraction of B weakly dominated by at least one point of A."""
    if len(B) == 0:
        return float('nan')
    if len(A) == 0:
        return 0.0
    return float(np.mean([np.any(np.all(A <= b, axis=1)) for b in B]))


def coverage_size_matched(A: np.ndarray, B: np.ndarray, n_subsamples: int = 200, seed: int = 0) -> tuple:
    """(C(A, B), C(B, A)) with both fronts subsampled to the smaller front's size, averaged
    over n_subsamples draws. The plain C-metric grows with the covering front's size (every
    extra point is another chance to dominate); size matching removes that advantage."""
    if len(A) == 0 or len(B) == 0:
        return float('nan'), float('nan')
    n = min(len(A), len(B))
    if len(A) == len(B):
        return coverage(A, B), coverage(B, A)
    gen = np.random.default_rng(seed)
    ab, ba = [], []
    for _ in range(n_subsamples):
        a = A[gen.choice(len(A), n, replace=False)]
        b = B[gen.choice(len(B), n, replace=False)]
        ab.append(coverage(a, b))
        ba.append(coverage(b, a))
    return float(np.mean(ab)), float(np.mean(ba))


def pairwise_indicators(A: np.ndarray, B: np.ndarray, weights: np.ndarray) -> Dict[str, tuple]:
    """All indicators for one fold, as (value for A, value for B).

    Unary indicators (HV, R2, IGD+) score each front on its own (IGD+ against the
    non-dominated union of both fronts); binary indicators are directional pairs
    (C(A,B), C(B,A)) and (I_eps+(A->B), I_eps+(B->A)). The C-metric is size-matched
    (coverage_size_matched). All use non-dominated subsets."""
    A = non_dominated(A)
    B = non_dominated(B)
    reference = non_dominated(np.vstack([A, B])) if len(A) + len(B) else np.empty((0, A.shape[1]))
    return {
        'Hypervolume': (hypervolume(A), hypervolume(B)),
        'R2':          (r2(A, weights), r2(B, weights)),
        'IGD+':        (igd_plus(A, reference), igd_plus(B, reference)),
        'C-metric':    coverage_size_matched(A, B),
        'Epsilon+':    (epsilon_plus(A, B), epsilon_plus(B, A)),
    }
