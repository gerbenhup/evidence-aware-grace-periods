"""Multi-objective optimisation of the alarm-policy parameters (pymoo U-NSGA-III)."""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import pymoo.core.callback
import pymoo.core.problem
import pymoo.core.termination
import pymoo.optimize
from pymoo.algorithms.moo.unsga3 import UNSGA3
from pymoo.operators.crossover.sbx import SBX
from pymoo.operators.mutation.pm import PM
from pymoo.operators.sampling.lhs import LHS
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting
from pymoo.util.ref_dirs import get_reference_directions

from . import metrics
from .config import Config
from .simulation import OBJECTIVES, Evaluator


class PolicyProblem(pymoo.core.problem.Problem):
    """Vectorised problem: a whole population is evaluated in one parallel kernel call.

    Objectives are returned sign-flipped to minimisation. Inequality constraints keep every
    objective between `clinical_ideal` and `clinical_nadir`."""

    def __init__(self, config: Config, evaluator: Evaluator) -> None:
        self.evaluator = evaluator
        bounds = config.optimization.policies[evaluator.policy]
        names = list(config.objectives.minimization)
        if tuple(names) != OBJECTIVES:
            raise ValueError(f'objectives must be {OBJECTIVES}')
        self.signs = np.array([1.0 if config.objectives.minimization[n] else -1.0 for n in names])
        self.ideal_min = np.array([config.objectives.clinical_ideal[n] for n in names]) * self.signs
        self.nadir_min = np.array([config.objectives.clinical_nadir[n] for n in names]) * self.signs
        super().__init__(
            n_var=len(bounds), n_obj=len(names), n_ieq_constr=2 * len(names),
            xl=np.array([b[0] for b in bounds.values()], dtype=float),
            xu=np.array([b[1] for b in bounds.values()], dtype=float),
        )

    def _evaluate(self, X, out, *args, **kwargs):
        F = self.evaluator.evaluate(X) * self.signs
        out['F'] = F
        out['G'] = np.hstack([self.ideal_min - F, F - self.nadir_min])


class DeltaHypervolumeTermination(pymoo.core.termination.Termination):
    """Stop when the hypervolume of the archive of all feasible points found so far has not
    improved by at least `threshold` for more than `patience` generations.

    The hypervolume is computed in the same normalised objective space as the analysis
    (log-FAR, clinical ideal/nadir), so "converged" means converged on what is compared.
    `max_evals` is a safety cap that should never bind; hitting it is recorded."""

    def __init__(self, space: metrics.ObjectiveSpace, threshold: float, patience: int, max_evals: int) -> None:
        super().__init__()
        self.space = space
        self.threshold = threshold
        self.patience = patience
        self.max_evals = max_evals
        self.archive: Optional[np.ndarray] = None
        self.hv = 0.0
        self.delta_hv = 0.0
        self.last_improvement_gen = 0
        self.reason: Optional[str] = None
        self._nds = NonDominatedSorting()

    def _update(self, algorithm):
        F = algorithm.pop.get('F')
        CV = algorithm.pop.get('CV').ravel()
        feasible = self.space.normalize_minimized(F[CV == 0]) if np.any(CV == 0) else np.empty((0, F.shape[1]))

        if len(feasible):
            merged = feasible if self.archive is None else np.vstack([self.archive, feasible])
            self.archive = merged[self._nds.do(merged, only_non_dominated_front=True)]
            new_hv = metrics.hypervolume(self.archive)
        else:
            new_hv = self.hv
        self.delta_hv = new_hv - self.hv
        self.hv = new_hv
        if self.delta_hv >= self.threshold:
            self.last_improvement_gen = algorithm.n_gen

        if algorithm.evaluator.n_eval >= self.max_evals:
            self.reason = 'max_evals'
            return 1.0
        if algorithm.n_gen - self.last_improvement_gen > self.patience:
            self.reason = 'delta_hv'
            return 1.0
        return 0.0


class _HistoryCallback(pymoo.core.callback.Callback):

    def __init__(self, progress=None) -> None:
        super().__init__()
        self.history: List[dict] = []
        self._t0 = time.perf_counter()
        self.progress = progress
        self.reason: Optional[str] = None

    def notify(self, algorithm):
        # pymoo deep-copies the termination object, so read its state from the algorithm
        term = algorithm.termination
        self.reason = getattr(term, 'reason', None)
        self.history.append({
            'F': algorithm.pop.get('F').copy(), 'X': algorithm.pop.get('X').copy(), 'CV': algorithm.pop.get('CV').copy(),
            'n_eval': algorithm.evaluator.n_eval, 't': time.perf_counter() - self._t0,
            'hv': getattr(term, 'hv', np.nan), 'delta_hv': getattr(term, 'delta_hv', np.nan),
        })
        if self.progress is not None:
            self.progress.update(1)
            self.progress.set_postfix(hv=f'{term.hv:.4f}', stall=f'{algorithm.n_gen - term.last_improvement_gen}/{term.patience}', evals=algorithm.evaluator.n_eval)


@dataclass
class OptimizationResult:
    policy: str
    variables: List[str]
    seed: int
    history: List[dict]
    exec_time: float
    terminated_by: str

    @property
    def n_eval(self) -> int:
        return int(self.history[-1]['n_eval']) if self.history else 0

    @property
    def final_hv(self) -> float:
        return float(self.history[-1]['hv']) if self.history else float('nan')


def make_algorithm(config: Config, n_obj: int) -> UNSGA3:
    o = config.optimization
    return UNSGA3(
        ref_dirs=get_reference_directions('energy', n_obj, n_points=o.pop_size, seed=0),
        pop_size=o.pop_size,
        sampling=LHS(),
        eliminate_duplicates=True,
        crossover=SBX(eta=o.sbx_eta, prob=o.sbx_prob),
        mutation=PM(eta=o.pm_eta),
    )


def optimize(config: Config, evaluator: Evaluator, seed: int, progress: bool = True) -> OptimizationResult:
    from tqdm import tqdm
    problem = PolicyProblem(config, evaluator)
    space = metrics.ObjectiveSpace(config)
    termination = DeltaHypervolumeTermination(space, config.optimization.threshold, config.optimization.patience,
                                              config.optimization.max_evals)
    bar = tqdm(desc=f'{evaluator.policy} generations', unit='gen', leave=False, disable=not progress)
    callback = _HistoryCallback(bar)
    t0 = time.perf_counter()
    pymoo.optimize.minimize(problem, make_algorithm(config, problem.n_obj), termination,
                            seed=seed, callback=callback, verbose=False, save_history=False)
    bar.close()
    return OptimizationResult(evaluator.policy, evaluator.variables, seed, callback.history,
                              time.perf_counter() - t0, callback.reason or 'unknown')


@dataclass
class Pareto:
    pareto_set: List[Dict[str, float]]
    pareto_front: List[Dict[str, float]]


def _rt_informative(front_rows: np.ndarray, rt_nadir: float) -> np.ndarray:
    """Drop degenerate solutions without any EMS true positive (response time at nadir)."""
    return front_rows[:, OBJECTIVES.index('EMS_response_time')] < rt_nadir


def pareto_from_history(config: Config, result: OptimizationResult) -> Pareto:
    """Non-dominated set of all feasible solutions evaluated during the optimisation."""
    tol = config.optimization.pareto_tol
    F = np.vstack([g['F'] for g in result.history])
    X = np.vstack([g['X'] for g in result.history])
    CV = np.vstack([g['CV'] for g in result.history]).ravel()
    signs = np.array([1.0 if config.objectives.minimization[n] else -1.0 for n in OBJECTIVES])

    keep = CV == 0
    F, X = F[keep], X[keep]
    keep = _rt_informative(F * signs, config.objectives.clinical_nadir['EMS_response_time'])
    F, X = F[keep], X[keep]
    if len(F) == 0:
        return Pareto([], [])

    _, unique = np.unique(np.round(F / tol) * tol, axis=0, return_index=True)
    F, X = F[unique], X[unique]
    nd = NonDominatedSorting().do(F, only_non_dominated_front=True)
    F, X = F[nd], X[nd]
    return Pareto(
        [dict(zip(result.variables, map(float, x))) for x in X],
        [dict(zip(OBJECTIVES, map(float, f * signs))) for f in F],
    )


def pareto_on_records(config: Config, evaluator: Evaluator, pareto_set: List[Dict[str, float]]) -> Pareto:
    """Re-evaluate a (validation) Pareto set on other records (the test set). The set is kept
    as selected on validation data; only degenerate points without EMS true positive are
    removed, with the same rule as for the validation front."""
    if not pareto_set:
        return Pareto([], [])
    fronts = evaluator.evaluate_dicts(pareto_set)
    rows = np.array([[ov[n] for n in OBJECTIVES] for ov in fronts])
    keep = _rt_informative(rows, config.objectives.clinical_nadir['EMS_response_time'])
    return Pareto([dv for dv, k in zip(pareto_set, keep) if k], [ov for ov, k in zip(fronts, keep) if k])
