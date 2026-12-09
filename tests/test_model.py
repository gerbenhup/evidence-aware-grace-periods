"""Exact sensor evidence (S9), extension (S2), kernels (S3, S4), shared draws, S8 and termination."""
import math

import numpy as np
import pytest

from ohca import kernels
from ohca.config import Config
from ohca.detection import EXTENSIONS, exact_increments, extend_llr
from ohca.simulation import Evaluator

CFG = Config.load()
PI, R = CFG.onset_probability, 1 / CFG.model.D
O_STAR = CFG.stationary_odds
SM = CFG.stochastic_matrix


def _filter(dllr):
    """The kernels' filter with the policy evidence off: O_0 = O* exp(dLLR_0), then predict and update."""
    sm00, sm01, sm10, sm11 = SM[0, 0], SM[0, 1], SM[1, 0], SM[1, 1]
    log_o = np.empty(len(dllr))
    o = O_STAR * math.exp(dllr[0])
    log_o[0] = math.log(o)
    for k in range(1, len(dllr)):
        o = kernels._predict(o, sm00, sm01, sm10, sm11) * math.exp(dllr[k])
        log_o[k] = math.log(o)
    return log_o


@pytest.mark.parametrize('seed', range(5))
def test_filter_reduces_to_stationary_odds_times_likelihood_ratio(seed):
    g = np.random.default_rng(seed)
    # daily wear (strongly negative), an onset to positive values, noise
    llr = np.concatenate([g.normal(-25, 3, 300), np.linspace(-25, 8, 15), g.normal(8, 1.5, 60), g.normal(-15, 4, 100)])
    log_o = _filter(exact_increments(llr, PI, R))
    np.testing.assert_allclose(log_o, math.log(O_STAR) + llr, rtol=0, atol=1e-9)


def test_exact_increment_no_underflow():
    d = exact_increments(np.array([-700.0, -720.0, 5.0]), PI, R)
    assert np.all(np.isfinite(d))


def test_first_increment_is_first_llr():
    assert exact_increments(np.array([-3.0, -4.0]), PI, R)[0] == pytest.approx(-3.0)


@pytest.mark.parametrize('model', ['level_noise', 'ar1'])
def test_extension_keeps_level(model):
    g = np.random.default_rng(0)
    post = g.normal(6.0, 1.0, 20)
    ext = np.array([extend_llr(post, 75, np.random.default_rng(s), model) for s in range(400)])
    assert abs(ext[:, -15:].mean() - post.mean()) < 0.15          # no drift over 75 s
    assert 0.8 < ext[:, -15:].std() / post.std() < 1.2


def test_random_walk_drifts():
    post = np.random.default_rng(0).normal(6.0, 1.0, 20)
    ext = np.array([extend_llr(post, 75, np.random.default_rng(s), 'random_walk') for s in range(400)])
    assert ext[:, -1].std() > 3 * post.std()
    assert set(EXTENSIONS) == {'level_noise', 'ar1', 'random_walk'}


# ---- kernels --------------------------------------------------------------------------------

def _run(policy, params, dllr, ann, onset, sf=None):
    out = np.zeros(kernels.N_STATS)
    icdf_x = np.array([0.0, 1.0])
    icdf_y = np.array([5.0, 5.0])                  # the wearer always responds after 5 s
    sf = np.clip(1 - np.arange(200) / 100.0, 1e-3, 1) if sf is None else sf
    kernels.simulate_record(out, policy, np.asarray(params, float), np.exp(dllr), ann, onset, O_STAR, SM, 1.0,
                            np.array(CFG.threshold_bounds), -10.0, 90.0, np.uint64(1), icdf_x, icdf_y, sf)
    return out


def test_aa_time_at_step_start():
    n = 200
    onset = 100.0
    dllr = np.full(n, -10.0)
    dllr[100:] = 40.0                              # evidence jumps at onset
    ann = np.zeros(n, np.bool_)
    ann[100:] = True                               # occluded: the wearer cannot respond
    out = _run(kernels.FDGP, [0.0, 0.5, 0.0], dllr, ann, onset)   # local alarm at the onset step; FDGP escalates one step later
    assert out[3] == 1.0 and out[7] == pytest.approx(1.0)        # AA-time measured to the start of the EMS step


def test_window_bounds():
    n = 200
    onset = 100.0
    dllr = np.full(n, -10.0)
    ann = np.zeros(n, np.bool_)
    ann[100:] = True
    for k, expect in ((89, 0.0), (90, 1.0)):       # alarm at onset - 11 s: false; at onset - 10 s: detection
        d = dllr.copy()
        d[k:] = 40.0
        a = ann.copy()
        a[k:] = True
        out = _run(kernels.FDGP, [0.0, 0.5, 0.0], d, a, onset)
        assert out[3] == expect
    d = dllr.copy(); d[90:] = 40.0; a = ann.copy(); a[90:] = True
    assert _run(kernels.FDGP, [0.0, 0.5, 0.0], d, a, onset)[7] == pytest.approx(-9.0)   # EMS one step after the local alarm


def test_eagp_cancel_step_has_no_nonresponse_evidence():
    """S3: at the step the wearer cancels, the posterior is prior * lrd * exp(UILLR) only.
    Local alarm at step 5 (posterior O* 1e5: above tau_LA_up = 10 O*, below tau_EMS_up = 1e10 O*); the
    wearer cancels at step 10 (t = 5 s), the only step whose survival ratio S(4)/S(5) is huge (1e30).
    With UILLR = -30: if that ratio were applied at the cancel step, the posterior would stay near
    O* 1e5 * 1e30 * e^-30 > tau_EMS_up and an EMS alarm would follow; without it nothing follows."""
    n = 60
    dllr = np.zeros(n)
    dllr[5] = math.log(1e5)
    ann = np.zeros(n, np.bool_)
    sf = np.ones(200)
    sf[5:] = 1e-30
    params = [-30.0, 0.0, 0.1, 0.0, 1.0]   # UILLR, tau_LA_down = 1e-15 O*, tau_LA_up = 10 O*, tau_EMS_down low, tau_EMS_up = 1e10 O*
    la_lower, la_upper, ems_lower, ems_upper = kernels.eagp_thresholds(np.array(params), np.array(CFG.threshold_bounds))
    assert la_upper == pytest.approx(10 * O_STAR) and ems_upper == pytest.approx(1e10 * O_STAR)
    out = _run(kernels.EAGP, params, dllr, ann, -1.0, sf)
    assert out[2] == 1                             # exactly one false local alarm
    assert out[5] == 0                             # and no EMS alarm after the cancellation


def test_shared_response_stream():
    from ohca.cv import FoldId
    f = FoldId(0, 0)
    assert Evaluator.stream_key_for(CFG, f, 'val', 'FDGP') == Evaluator.stream_key_for(CFG, f, 'val', 'EAGP')
    assert Evaluator.stream_key_for(CFG, f, 'val', 'FDGP') != Evaluator.stream_key_for(CFG, f, 'test', 'FDGP')


def test_no_ems_detection_is_infeasible():
    from ohca.optimization import PolicyProblem

    class FakeEvaluator:
        policy = 'FDGP'
        variables = ['UILLR', 'x0', 'grace_period']

        def stats(self, X):
            S = np.zeros((len(X), kernels.N_OUT))
            S[:, 0], S[:, 1] = 5, 5        # LA TP / FN
            S[:, 4] = 10                   # no EMS detection
            S[:, 6] = 86400.0 * 10
            return S

        def objectives_from_stats(self, S):
            return Evaluator.objectives_from_stats(self, S)

    ev = FakeEvaluator()
    ev.m1 = 90.0
    out = {}
    PolicyProblem(CFG, ev)._evaluate(np.zeros((2, 3)), out)
    assert np.all(np.isfinite(out['F']))
    assert np.all(out['G'][:, -1] > 0)             # the detection constraint is violated


def test_termination_after_exactly_patience_generations():
    from ohca import metrics
    from ohca.optimization import DeltaHypervolumeTermination

    class Pop:
        def __init__(self):
            self.F = np.array([[-0.5, 1e-6, -0.5, 1e-6, 10.0]])   # inside the clinical box

        def get(self, k):
            return self.F if k == 'F' else np.zeros((1, 1))

    class Alg:
        def __init__(self):
            self.pop, self.n_gen = Pop(), 0
            self.evaluator = type('E', (), {'n_eval': 0})()

    term = DeltaHypervolumeTermination(metrics.ObjectiveSpace(CFG), 1e-4, 10, 10 ** 9)
    alg = Alg()
    stops = []
    for gen in range(1, 30):
        alg.n_gen = gen
        stops.append(term._update(alg))
    # generation 1 improves (from 0); stop once 10 generations have passed without improvement
    assert stops.index(1.0) + 1 == 11
