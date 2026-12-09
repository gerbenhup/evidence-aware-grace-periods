"""Repeated K-fold cross-validation over participants.

Each repetition r draws one partition of the participants into K folds of equal size. Fold
(r, k) tests on fold k; the remaining participants are split into train/val by a seeded
draw. Both draws are stratified by each participant's number of analysed occlusions
(`_stratified_deal`), so the folds hold similar numbers of occlusions. Participants are the
sampling unit, so all records of a participant always end up in the same set.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import List, Sequence, Tuple

import numpy as np
import pandas as pd

from . import rng
from .config import Config


@dataclass(frozen=True)
class FoldId:
    r: int
    k: int

    @property
    def name(self) -> str:
        return f'r{self.r:02d}-k{self.k}'

    @staticmethod
    def parse(text: str) -> 'FoldId':
        """Accepts 'r:k', 'rRR-kK'."""
        text = text.strip()
        if ':' in text:
            r, k = text.split(':')
            return FoldId(int(r), int(k))
        if text.startswith('r') and '-k' in text:
            r, k = text[1:].split('-k')
            return FoldId(int(r), int(k))
        raise ValueError(f'Cannot parse fold id {text!r} (use r:k)')


@dataclass(frozen=True)
class FoldSplit:
    fold: FoldId
    train: Tuple[str, ...]
    val: Tuple[str, ...]
    test: Tuple[str, ...]

    def __getitem__(self, dataset: str) -> Tuple[str, ...]:
        return getattr(self, dataset)

    def to_json(self) -> str:
        return json.dumps({'r': self.fold.r, 'k': self.fold.k, 'train': self.train, 'val': self.val, 'test': self.test}, indent=2)

    @staticmethod
    def from_json(text: str) -> 'FoldSplit':
        d = json.loads(text)
        return FoldSplit(FoldId(d['r'], d['k']), tuple(d['train']), tuple(d['val']), tuple(d['test']))


def _deal(members: Sequence[str], n_groups: int, gen: np.random.Generator) -> List[List[str]]:
    """Shuffle the members and deal them round-robin over n_groups, starting at a random
    group. Group sizes differ by at most one."""
    groups: List[List[str]] = [[] for _ in range(n_groups)]
    position = int(gen.integers(n_groups))
    members = list(members)
    gen.shuffle(members)
    for member in members:
        groups[position % n_groups].append(member)
        position += 1
    return groups


def _stratified_deal(participants: pd.DataFrame, n_groups: int, gen: np.random.Generator) -> List[List[str]]:
    """Stratified by the number of analysed occlusions: participants sorted by that number (ties
    by id) form blocks of n_groups; each block is shuffled and dealt one participant per group, so
    every group gets one participant from each block."""
    if len(participants) % n_groups != 0:
        raise ValueError(f'{len(participants)} participants cannot be dealt into {n_groups} equal groups')
    order = participants.sort_values(['n_occlusions', 'participant_id'], kind='stable')['participant_id'].tolist()
    groups: List[List[str]] = [[] for _ in range(n_groups)]
    for b in range(0, len(order), n_groups):
        block = order[b:b + n_groups]
        gen.shuffle(block)
        for g, member in enumerate(block):
            groups[g].append(member)
    return groups


def partition(participants: pd.DataFrame, k: int, gen: np.random.Generator) -> List[List[str]]:
    return _stratified_deal(participants, k, gen)


def make_split(config: Config, participants: pd.DataFrame, fold: FoldId) -> FoldSplit:
    n = len(participants)
    k = config.cv.k
    if n % k != 0:
        raise ValueError(f'{n} participants cannot be split into {k} equal folds')
    n_test = n // k

    folds = partition(participants, k, rng.generator(config.seed.base_seed, 'partition', fold.r))
    test = sorted(folds[fold.k])

    rest = participants[~participants['participant_id'].isin(test)]
    n_val = config.cv.n_val
    if (n - n_test) % n_val != 0:
        raise ValueError('cv.n_val must divide the number of non-test participants')
    inner = _stratified_deal(
        rest,
        (n - n_test) // n_val,
        rng.generator(config.seed.base_seed, 'inner', fold.r, fold.k),
    )
    val = sorted(inner[0])
    train = sorted(pid for group in inner[1:] for pid in group)
    return FoldSplit(fold, tuple(train), tuple(val), tuple(test))


def all_folds(config: Config) -> List[FoldId]:
    return [FoldId(r, k) for r in range(config.cv.r) for k in range(config.cv.k)]


def parse_folds(config: Config, specs: Sequence[str]) -> List[FoldId]:
    if not specs or list(specs) == ['all']:
        return all_folds(config)
    folds = [FoldId.parse(s) for s in specs]
    for f in folds:
        if not (0 <= f.r < config.cv.r and 0 <= f.k < config.cv.k):
            raise ValueError(f'Fold {f.name} outside r<{config.cv.r}, k<{config.cv.k}')
    return folds


def fold_dir(config: Config, fold: FoldId) -> Path:
    return config.paths.resolve('output_dir') / 'folds' / fold.name


def get_split(config: Config, participants: pd.DataFrame, fold: FoldId) -> FoldSplit:
    """Load the fold's split, creating it on first use. A stored split that differs from the
    one the current configuration would produce is an error (never silently reused)."""
    split = make_split(config, participants, fold)
    path = fold_dir(config, fold) / 'split.json'
    if path.exists():
        stored = FoldSplit.from_json(path.read_text(encoding='utf-8'))
        if stored != split:
            raise RuntimeError(f'{path} does not match the split implied by the current configuration')
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(split.to_json(), encoding='utf-8')
    return split
