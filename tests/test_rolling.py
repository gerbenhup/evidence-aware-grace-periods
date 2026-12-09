"""The numba rolling statistics equal numpy's sliding-window computation."""
import numpy as np
import pytest

from ohca.detector import _rolling


@pytest.mark.parametrize('fn', [np.mean, np.std, np.max, np.min])
def test_rolling_matches_numpy(fn):
    x = np.cumsum(np.random.default_rng(0).normal(size=5000)) * 300.0 + 1e4   # drifting, large offset
    ref = fn(np.lib.stride_tricks.sliding_window_view(x, 64), axis=-1)
    ref = np.pad(ref, (63, 0), mode='edge')
    np.testing.assert_allclose(_rolling(x, 64, fn), ref, rtol=1e-10, atol=1e-9)
