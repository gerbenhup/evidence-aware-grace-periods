"""Stratified repeated K-fold splits (S7)."""
import numpy as np
import pandas as pd

from ohca import cv, rng
from ohca.config import Config


def _participants(seed=1):
    g = np.random.default_rng(seed)
    return pd.DataFrame({'participant_id': [f'{i + 1:03d}' for i in range(60)], 'n_occlusions': g.integers(0, 40, 60)})


def test_split_sizes_and_disjoint():
    cfg = Config.load()
    parts = _participants()
    for r in range(cfg.cv.r):
        tests = []
        for k in range(cfg.cv.k):
            s = cv.make_split(cfg, parts, cv.FoldId(r, k))
            assert (len(s.test), len(s.val), len(s.train)) == (6, 18, 36)
            assert not (set(s.test) & set(s.val) or set(s.test) & set(s.train) or set(s.val) & set(s.train))
            tests += s.test
        assert sorted(tests) == sorted(parts.participant_id)     # every participant tested once per repetition


def test_one_participant_per_block():
    cfg = Config.load()
    parts = _participants()
    order = parts.sort_values(['n_occlusions', 'participant_id'], kind='stable').participant_id.tolist()
    block = {p: i // cfg.cv.k for i, p in enumerate(order)}
    for k in range(cfg.cv.k):
        s = cv.make_split(cfg, parts, cv.FoldId(0, k))
        assert sorted(block[p] for p in s.test) == list(range(6))


def test_stratification_narrows_occlusion_spread():
    cfg = Config.load()
    parts = _participants()
    n = dict(zip(parts.participant_id, parts.n_occlusions))
    strat, plain = [], []
    for r in range(cfg.cv.r):
        for k in range(cfg.cv.k):
            strat.append(sum(n[p] for p in cv.make_split(cfg, parts, cv.FoldId(r, k)).test))
        for grp in cv._deal(parts.participant_id, cfg.cv.k, rng.generator(cfg.seed.base_seed, 'partition', r)):
            plain.append(sum(n[p] for p in grp))
    assert np.ptp(strat) < np.ptp(plain)


def test_deterministic():
    cfg = Config.load()
    parts = _participants()
    assert cv.make_split(cfg, parts, cv.FoldId(2, 3)) == cv.make_split(cfg, parts, cv.FoldId(2, 3))
