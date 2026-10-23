"""Seed tree.

Every random stream in the pipeline is derived from `seed.base_seed` plus a purpose and a
key (repetition, fold, participant, ...) through `numpy.random.SeedSequence`. A stream
therefore depends only on *what* it is for, never on execution order, on which folds were
run together in one process, or on the number of worker threads. The global `np.random`
state is not used (pymoo seeds it itself, from the 'pymoo' purpose). Deterministic helpers
that only need a fixed draw (R2 weights, C-metric subsamples, permutation test, reference
directions) use seed 0.

The outer K-fold partition is keyed by repetition only: the K folds of one repetition
share one partition.
"""
from __future__ import annotations

from typing import Union

import numpy as np

PURPOSES = {
    'partition': 1,   # (r,)                       outer K-fold partition
    'inner':     2,   # (r, k)                     train/val split of the non-test part
    'detector':  3,   # (r, k, m)                  detector candidate m: TF init/dropout + batch sampler
    'val_batches': 4, # (r, k)                     fixed validation windows (shared by all candidates)
    'calibration': 5, # (r, k, m)                  calibration windows
    'extend':    6,   # (r, k, pid, record)        synthetic post-occlusion LLRD extension
    'pymoo':     7,   # (r, k)                     optimizer seed, identical for FDGP and EAGP
    'user':      8,   # (r, k, dataset[, policy])  counter-based user-response draws
    'band':      9,   # (panel key)                simulation of the simultaneous-band critical value
    'plane_band': 10, # (panel key)                same, for the other slices (slices.py)
}

DATASETS = {'train': 0, 'val': 1, 'test': 2}

Key = Union[int, str]


def _as_int(key: Key) -> int:
    if isinstance(key, str):
        if key in DATASETS:
            return DATASETS[key]
        return int(key)  # participant and record ids such as '001', '00007'
    return int(key)


def seed_sequence(base_seed: int, purpose: str, *keys: Key) -> np.random.SeedSequence:
    spawn_key = (PURPOSES[purpose],) + tuple(_as_int(k) for k in keys)
    return np.random.SeedSequence(entropy=int(base_seed), spawn_key=spawn_key)


def generator(base_seed: int, purpose: str, *keys: Key) -> np.random.Generator:
    return np.random.Generator(np.random.PCG64(seed_sequence(base_seed, purpose, *keys)))


def int_seed(base_seed: int, purpose: str, *keys: Key) -> int:
    """31-bit integer seed for libraries that only accept an int (TensorFlow, pymoo)."""
    return int(seed_sequence(base_seed, purpose, *keys).generate_state(1, np.uint32)[0] & 0x7FFFFFFF)


def uint64_key(base_seed: int, purpose: str, *keys: Key) -> np.uint64:
    """64-bit key for the counter-based generator in `kernels.py`."""
    return np.uint64(seed_sequence(base_seed, purpose, *keys).generate_state(1, np.uint64)[0])
