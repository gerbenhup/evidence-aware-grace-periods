"""Bayesian alarm policies (FDGP vs EAGP) for OHCA detection from wearable PPG/ACC."""
import os as _os
import sys as _sys

__version__ = '1.0.0'

# Intel MKL's threading layer can crash on the first LAPACK call on some Windows setups; the
# sequential layer suffices (numba and TensorFlow have their own thread pools). MKL reads the
# variable when numpy is first imported.
if 'numpy' not in _sys.modules:
    _os.environ.setdefault('MKL_THREADING_LAYER', 'SEQUENTIAL')
elif _os.environ.get('MKL_THREADING_LAYER') is None:
    import warnings as _warnings
    _warnings.warn('numpy was imported before ohca without MKL_THREADING_LAYER; with Intel MKL, LAPACK calls may '
                   'crash. Import ohca first or set MKL_THREADING_LAYER=SEQUENTIAL.')
